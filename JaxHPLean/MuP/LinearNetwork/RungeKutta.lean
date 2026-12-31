/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.MuP.LinearNetwork.Theory
public import JaxHPLean.Optimizers.RungeKutta

/-!
# Runge–Kutta training of the one-hidden-layer linear network

`rkStep p T d` is one step of the explicit method `T` on the sample `d`. Its
vector field is the displacement of an SGD step, which `Model.lean` defines from
the actual derivative of the loss, so `euler` gives back SGD (`rkStep_euler`).

* `stats_rkStep`: every stage acts on all hidden units by one common 2×2 matrix,
  so training stays closed in the three statistics of `Model.lean`.
* `ntp_rk_kernel_regime`, `ntp_rk_residual`: under the neural tangent
  parametrization each step multiplies the residual on its sample by
  `T.stability (-(2 η x²))`, in probability as the width grows.
* `mup_rk_training_limit`: under the maximal update parametrization the output
  after any number of steps has a deterministic limit.
* `mup_rk_feature_movement`, `ntp_rk_features_frozen`: in probability as the width grows,
  the mean squared movement of the hidden features in a step converges to a deterministic
  number under maximal update, and to zero under neural tangent.
-/

@[expose] public section

noncomputable section
namespace JaxHPLean.MuP
open MeasureTheory ProbabilityTheory Filter Set
open JaxHPLean.RungeKutta
open scoped Topology

variable {n : ℕ}

/-- The flow whose Euler step is SGD: minus each learning rate times the
derivative of the loss. -/
def field (p : Param) (d : ℝ × ℝ) (θ : Net n) : Net n := step p d θ - θ

/-- One Runge–Kutta step. All stages use the sample `d`. -/
def rkStep (p : Param) (T : Tableau) (d : ℝ × ℝ) (θ : Net n) : Net n := T.step (field p d) θ

/-- Runge–Kutta training: step `t` uses the sample `data t`. -/
def rkTrain (p : Param) (T : Tableau) (data : ℕ → ℝ × ℝ) : ℕ → Net n → Net n
  | 0, θ => θ
  | t + 1, θ => rkStep p T (data t) (rkTrain p T data t θ)

theorem rkStep_euler (p : Param) (d : ℝ × ℝ) (θ : Net n) : rkStep p euler d θ = step p d θ := by
  rw [rkStep, euler_step, field, add_sub_cancel]

theorem rkTrain_euler (p : Param) (data : ℕ → ℝ × ℝ) (t : ℕ) (θ : Net n) :
    rkTrain p euler data t θ = train p data t θ := by
  induction t with
  | zero => rfl
  | succ t ih => rw [rkTrain, train, rkStep_euler, ih]

/-! ## Closure in the three statistics -/

/-- The four numbers `m = (a, b, c, e)` act on every hidden unit `(u, v)` alike:
`u ↦ a u + lrIn mult b v` and `v ↦ lrOut mult c u + e v`. -/
def unitMap (p : Param) (m : ℝ × ℝ × ℝ × ℝ) (θ : Net n) : Net n := fun i ↦
  (m.1 * (θ i).1 + p.lrIn * p.mult * m.2.1 * (θ i).2,
   p.lrOut * p.mult * m.2.2.1 * (θ i).1 + m.2.2.2 * (θ i).2)

/-- The statistics of `unitMap p m θ`, from the statistics `S = (A, B, F)` of `θ`. -/
def lift (c : Coef) (m : ℝ × ℝ × ℝ × ℝ) (S : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  (m.1 ^ 2 * S.1 + 2 * c.a₁ * m.1 * m.2.1 * S.2.2 + c.a₂ * m.2.1 ^ 2 * S.2.1,
   c.b₂ * m.2.2.1 ^ 2 * S.1 + 2 * c.b₁ * m.2.2.1 * m.2.2.2 * S.2.2 + m.2.2.2 ^ 2 * S.2.1,
   c.k₂ * m.1 * m.2.2.1 * S.1 + c.k₁ * m.2.1 * m.2.2.2 * S.2.1 +
     (m.1 * m.2.2.2 + c.r * m.2.1 * m.2.2.1) * S.2.2)

/-- The flow on the four numbers that `field` induces, with `S` the statistics
at the start of the step. -/
def unitField (c : Coef) (d : ℝ × ℝ) (S : ℝ × ℝ × ℝ) (m : ℝ × ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ × ℝ :=
  -((d.1 * (lift c m S).2.2 - d.2) * d.1) • (c.r * m.2.2.1, m.2.2.2, m.1, c.r * m.2.1)

/-- One Runge–Kutta step on the statistics. -/
def rkStatsStep (c : Coef) (T : Tableau) (d : ℝ × ℝ) (S : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  lift c (T.step (unitField c d S) (1, 0, 0, 1)) S

/-- `t` steps of `rkStatsStep` from the statistics `S`, step `t` using the sample `data t`: the
statistics of Runge–Kutta training `rkTrain`, computed without the weights
(`stats_rkTrain`). -/
def rkStatsTrain (c : Coef) (T : Tableau) (data : ℕ → ℝ × ℝ) : ℕ → ℝ × ℝ × ℝ → ℝ × ℝ × ℝ
  | 0, S => S
  | t + 1, S => rkStatsStep c T (data t) (rkStatsTrain c T data t S)

/-- A common linear transformation of the units acts on statistics by `lift`. -/
private theorem stats_unitMap (p : Param) (m : ℝ × ℝ × ℝ × ℝ) (θ : Net n)
    (hn : n ≠ 0) (hs : p.std ≠ 0) :
    stats p (unitMap p m θ) = lift (coef p n) m (stats p θ) := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn
  simp only [stats, out, lift, coef, unitMap, Finset.sum_div, Finset.mul_sum,
    ← Finset.sum_add_distrib]
  refine Prod.ext ?_ (Prod.ext ?_ ?_) <;> simp only
  all_goals
    apply Finset.sum_congr rfl
    intro i _
    field_simp
    ring

/-- The weight field agrees with the field on the four matrix entries. -/
private theorem field_unitMap (p : Param) (d : ℝ × ℝ) (m : ℝ × ℝ × ℝ × ℝ) (θ : Net n)
    (hn : n ≠ 0) (hs : p.std ≠ 0) :
    field p d (unitMap p m θ) = unitMap p (unitField (coef p n) d (stats p θ) m) θ := by
  funext i
  rw [field, Pi.sub_apply, step_eq, out_eq, stats_unitMap p m θ hn hs, unitField]
  generalize d.1 * (lift (coef p n) m (stats p θ)).2.2 - d.2 = χ
  apply Prod.ext <;> simp only [unitMap, coef, Prod.fst_sub, Prod.snd_sub, Prod.smul_fst,
    Prod.smul_snd, smul_eq_mul] <;> ring

/-- One matrix acts on all hidden units throughout a Runge–Kutta step. -/
private theorem rkStep_unitMap (p : Param) (T : Tableau) (d : ℝ × ℝ) (θ : Net n) (hn : n ≠ 0)
    (hs : p.std ≠ 0) :
    rkStep p T d θ = unitMap p (T.step (unitField (coef p n) d (stats p θ)) (1, 0, 0, 1)) θ := by
  let L : (ℝ × ℝ × ℝ × ℝ) →ₗ[ℝ] Net n :=
    { toFun := fun m ↦ unitMap p m θ
      map_add' := by
        intro a b
        funext i
        apply Prod.ext <;>
          simp only [unitMap, Prod.fst_add, Prod.snd_add, Pi.add_apply, Prod.mk_add_mk] <;> ring
      map_smul' := by
        intro a b
        funext i
        apply Prod.ext <;> simp only [unitMap, Prod.smul_fst, Prod.smul_snd, smul_eq_mul,
          RingHom.id_apply, Pi.smul_apply, Prod.smul_mk] <;> ring }
  have id : L (1, 0, 0, 1) = θ := by
    change unitMap p (1, 0, 0, 1) θ = θ
    funext i
    simp [unitMap]
  have h := step_map L (G := unitField (coef p n) d (stats p θ)) (H := field p d)
    (θ := (1, 0, 0, 1)) (φ := θ) (fun v ↦ by
      rw [show θ + L v = L ((1, 0, 0, 1) + v) by rw [map_add, id]]
      exact field_unitMap p d _ θ hn hs) T
  rw [map_sub, id, add_sub_cancel] at h
  exact h

/-- Runge–Kutta training is closed in the three statistics, exactly and at every
finite width. The width enters only through the coefficients. -/
theorem stats_rkStep (p : Param) (T : Tableau) (d : ℝ × ℝ) (θ : Net n) (hn : n ≠ 0)
    (hs : p.std ≠ 0) : stats p (rkStep p T d θ) = rkStatsStep (coef p n) T d (stats p θ) := by
  rw [rkStep_unitMap p T d θ hn hs]
  exact stats_unitMap p _ θ hn hs

theorem stats_rkTrain (p : Param) (T : Tableau) (data : ℕ → ℝ × ℝ) (θ : Net n) (hn : n ≠ 0)
    (hs : p.std ≠ 0) (t : ℕ) :
    stats p (rkTrain p T data t θ) = rkStatsTrain (coef p n) T data t (stats p θ) := by
  induction t with
  | zero => rfl
  | succ t ih => rw [rkTrain, rkStatsTrain, stats_rkStep p _ _ _ hn hs, ih]

/-- The transformed statistics depend continuously on the coefficients, matrix and start. -/
theorem continuous_lift {X : Type*} [TopologicalSpace X] {c : X → Coef}
    (hc : ContinuousCoef c) {m : X → ℝ × ℝ × ℝ × ℝ} (hm : Continuous m)
    {S : X → ℝ × ℝ × ℝ} (hS : Continuous S) :
    Continuous fun x ↦ lift (c x) (m x) (S x) := by
  obtain ⟨h₁, h₂, h₃, h₄, h₅, h₆, h₇⟩ := hc
  unfold lift
  fun_prop

/-- The statistics after training vary continuously with the coefficients and start. -/
theorem continuous_rkStatsTrain {X : Type*} [TopologicalSpace X] {c : X → Coef}
    (hc : ContinuousCoef c) {S : X → ℝ × ℝ × ℝ} (hS : Continuous S)
    (T : Tableau) (data : ℕ → ℝ × ℝ) (t : ℕ) :
    Continuous fun x ↦ rkStatsTrain (c x) T data t (S x) := by
  induction t with
  | zero => exact hS
  | succ t ih =>
    let U := fun x ↦ rkStatsTrain (c x) T data t (S x)
    have hG : Continuous fun q : X × (ℝ × ℝ × ℝ × ℝ) ↦
        unitField (c q.1) (data t) (U q.1) q.2 := by
      obtain ⟨-, -, -, -, h₅, h₆, h₇⟩ := hc
      have hk₁ : Continuous fun q : X × (ℝ × ℝ × ℝ × ℝ) ↦ (c q.1).k₁ :=
        h₅.comp continuous_fst
      have hk₂ : Continuous fun q : X × (ℝ × ℝ × ℝ × ℝ) ↦ (c q.1).k₂ :=
        h₆.comp continuous_fst
      have hr : Continuous fun q : X × (ℝ × ℝ × ℝ × ℝ) ↦ (c q.1).r :=
        h₇.comp continuous_fst
      have hU : Continuous U := ih
      simp only [unitField, lift]
      fun_prop
    exact continuous_lift hc (continuous_step T (G := fun x ↦ unitField (c x) (data t) (U x))
      hG continuous_const) ih

/-! ## Maximal update parametrization -/

/-- The limit of the statistics `(A, B, F)` after `t` steps: the same recursion,
started from `(1, 1, 0)`. -/
def mupRkLimit (η : ℝ) (T : Tableau) (data : ℕ → ℝ × ℝ) (t : ℕ) : ℝ × ℝ × ℝ :=
  rkStatsTrain (mupCoef η) T data t (1, 1, 0)

/-- Runge–Kutta training has an infinite-width limit: after any number of steps
the output at any input `x` converges to `x` times the third limit statistic. -/
theorem mup_rk_training_limit (η : ℝ) (T : Tableau) (data : ℕ → ℝ × ℝ) (t : ℕ) (x : ℝ)
    {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n ↦ (drawLaw n).real {z |
      δ ≤ |out (mup η n) (rkTrain (mup η n) T data t (init (mup η n) z)) x -
        x * (mupRkLimit η T data t).2.2|}) atTop (𝓝 0) := by
  have hc : ContinuousCoef (fun _ : ℝ × ℝ × ℝ ↦ mupCoef η) := by
    unfold ContinuousCoef
    exact ⟨continuous_const, continuous_const, continuous_const, continuous_const,
      continuous_const, continuous_const, continuous_const⟩
  have h := continuous_rkStatsTrain hc continuous_id T data t
  have cont : Continuous fun S ↦ x * (rkStatsTrain (mupCoef η) T data t S).2.2 :=
    continuous_const.mul h.snd.snd
  refine (tendsto_gram cont.continuousAt hδ).congr' ?_
  filter_upwards [eventually_ne_atTop 0] with n hn
  have hs : (mup η n).std ≠ 0 := by simp [mup, hn]
  have start (z : Net n) : stats (mup η n) (init (mup η n) z) = gram z :=
    mup_stats η data 0 z hn
  simp only [out_eq, stats_rkTrain _ _ _ _ hn hs, coef_mup η hn, start, mupRkLimit]

/-! ## Linear residual dynamics -/

/-- The weighted sum of mean squares that sets the output response when the cross term vanishes. -/
private def gain (c : Coef) (S : ℝ × ℝ × ℝ) : ℝ := c.k₂ * S.1 + c.k₁ * S.2.1

/-- With no cross term, the step matrix has unit diagonal and equal off-diagonal entries.
The common entry follows a scalar field determined by the initial output and mean squares. -/
private theorem unit_step_line (c : Coef) (hr : c.r = 0) (T : Tableau) (d : ℝ × ℝ)
    (S : ℝ × ℝ × ℝ) :
    let G := fun s ↦ -((d.1 * (S.2.2 + gain c S * s) - d.2) * d.1)
    T.step (unitField c d S) (1, 0, 0, 1) = (1, T.step G 0, T.step G 0, 1) := by
  intro G
  let L := LinearMap.toSpanSingleton ℝ (ℝ × ℝ × ℝ × ℝ) (0, 1, 1, 0)
  have line := step_map L (G := G) (H := unitField c d S)
    (θ := 0) (φ := (1, 0, 0, 1)) (fun s ↦ by
      simp only [L, G, gain, unitField, lift, hr, LinearMap.toSpanSingleton_apply,
        Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul]
      ext <;> ring) T
  simpa [L] using line

/-- Without a cross term, if each mean square contributing to the output stays fixed,
a step preserves the gain and scales the residual by the stability polynomial. -/
private theorem rkStatsStep_linear (c : Coef) (hr : c.r = 0)
    (ha : c.k₂ = 0 ∨ c.a₁ = 0 ∧ c.a₂ = 0) (hb : c.k₁ = 0 ∨ c.b₁ = 0 ∧ c.b₂ = 0)
    (T : Tableau) (d : ℝ × ℝ) (S : ℝ × ℝ × ℝ) :
    let W := rkStatsStep c T d S
    gain c W = gain c S ∧
      d.1 * W.2.2 - d.2 = T.stability (-(gain c S * d.1 ^ 2)) * (d.1 * S.2.2 - d.2) := by
  let G := fun s ↦ -((d.1 * (S.2.2 + gain c S * s) - d.2) * d.1)
  let z := -(gain c S * d.1 ^ 2)
  have scale := step_map (LinearMap.toSpanSingleton ℝ ℝ (gain c S * d.1))
    (G := G) (H := fun r ↦ z * (r - d.2)) (θ := 0) (φ := d.1 * S.2.2) (fun s ↦ by
      simp only [LinearMap.toSpanSingleton_apply, smul_eq_mul, G, z]
      ring) T
  have h := step_linear T z d.2 (d.1 * S.2.2)
  rw [scale, LinearMap.toSpanSingleton_apply, smul_eq_mul, sub_zero] at h
  simp only [rkStatsStep, unit_step_line c hr, lift, hr]
  constructor
  · unfold gain
    rcases ha with a | ⟨a, a'⟩ <;> rcases hb with b | ⟨b, b'⟩ <;> simp [*]
  · refine Eq.trans ?_ h
    dsimp only [G, gain]
    ring

/-- From unit mean squares, when only constant mean squares contribute and the cross term vanishes,
each sample sees the same gain, even if the samples change during training. -/
private theorem rkStatsTrain_linear (c : Coef) (hr : c.r = 0)
    (ha : c.k₂ = 0 ∨ c.a₁ = 0 ∧ c.a₂ = 0) (hb : c.k₁ = 0 ∨ c.b₁ = 0 ∧ c.b₂ = 0)
    (T : Tableau) (data : ℕ → ℝ × ℝ) (t : ℕ) (F : ℝ) :
    let S := fun k ↦ rkStatsTrain c T data k (1, 1, F)
    let d := data t
    d.1 * (S (t + 1)).2.2 - d.2 =
      T.stability (-((c.k₂ + c.k₁) * d.1 ^ 2)) * (d.1 * (S t).2.2 - d.2) := by
  intro S d
  have fixed : gain c (S t) = c.k₂ + c.k₁ := by
    induction t with
    | zero => simp [S, rkStatsTrain, gain]
    | succ t ih => exact (rkStatsStep_linear c hr ha hb T (data t) (S t)).1.trans ih
  rw [← fixed]
  exact (rkStatsStep_linear c hr ha hb T d (S t)).2

/-- With constant gain and no cross term, the residual on a repeated sample follows
a geometric progression from any initial output at unit mean squares. -/
theorem rkStatsTrain_residual (c : Coef) (hr : c.r = 0)
    (ha : c.k₂ = 0 ∨ c.a₁ = 0 ∧ c.a₂ = 0) (hb : c.k₁ = 0 ∨ c.b₁ = 0 ∧ c.b₂ = 0)
    (T : Tableau) (d : ℝ × ℝ) (t : ℕ) (F : ℝ) :
    d.1 * (rkStatsTrain c T (fun _ ↦ d) t (1, 1, F)).2.2 - d.2 =
      T.stability (-((c.k₂ + c.k₁) * d.1 ^ 2)) ^ t * (d.1 * F - d.2) := by
  induction t with
  | zero => simp [rkStatsTrain]
  | succ t ih =>
    rw [rkStatsTrain_linear c hr ha hb T (fun _ ↦ d) t F, ih,
      pow_succ' (T.stability _) t, mul_assoc (T.stability _)]

/-! ## Neural tangent parametrization -/

/-- The neural tangent output is continuous in the three initial statistics and inverse width. -/
private theorem continuous_ntp_rk (η : ℝ) (T : Tableau) (data : ℕ → ℝ × ℝ) (t : ℕ) (x : ℝ) :
    Continuous fun q : ℝ × ℝ × ℝ × ℝ ↦
      x * (rkStatsTrain (ntpCoef η q.2.2.2) T data t (q.1, q.2.1, q.2.2.1)).2.2 := by
  have hc : ContinuousCoef (fun q : ℝ × ℝ × ℝ × ℝ ↦ ntpCoef η q.2.2.2) := by
    simp only [ContinuousCoef, ntpCoef]
    exact ⟨by fun_prop, by fun_prop, by fun_prop, by fun_prop, continuous_const,
      continuous_const, by fun_prop⟩
  have hS : Continuous fun q : ℝ × ℝ × ℝ × ℝ ↦ (q.1, q.2.1, q.2.2.1) := by fun_prop
  exact continuous_const.mul (continuous_rkStatsTrain hc hS T data t).snd.snd

/-- The neural tangent output at finite width is given by the recursion on statistics. -/
private theorem ntp_rk_output (η : ℝ) (T : Tableau) (data : ℕ → ℝ × ℝ) (t : ℕ) (x : ℝ)
    (z : Net n) (hn : n ≠ 0) :
    out (ntp η n) (rkTrain (ntp η n) T data t (init (ntp η n) z)) x =
      x * (rkStatsTrain (ntpCoef η (1 / n)) T data t
        ((gram z).1, (gram z).2.1, √n * (gram z).2.2)).2.2 := by
  have start : stats (ntp η n) (init (ntp η n) z) =
      ((gram z).1, (gram z).2.1, √n * (gram z).2.2) := ntp_stats η data 0 z hn
  rw [out_eq, stats_rkTrain _ _ _ _ hn (by simp [ntp]), coef_ntp η hn, start]

/-- An exact limiting relation between two residuals holds in probability at growing width. -/
private theorem ntp_rk_compare (η : ℝ) (T : Tableau) (data : ℕ → ℝ × ℝ) (t u : ℕ)
    (d : ℝ × ℝ) (κ : ℝ)
    (law : ∀ F, d.1 * (rkStatsTrain (ntpCoef η 0) T data t (1, 1, F)).2.2 - d.2 =
      κ * (d.1 * (rkStatsTrain (ntpCoef η 0) T data u (1, 1, F)).2.2 - d.2))
    {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n ↦ (drawLaw n).real {z |
      δ ≤ |(out (ntp η n) (rkTrain (ntp η n) T data t (init (ntp η n) z)) d.1 - d.2) -
        κ * (out (ntp η n) (rkTrain (ntp η n) T data u (init (ntp η n) z)) d.1 - d.2)|})
      atTop (𝓝 0) := by
  have h k := (continuous_ntp_rk η T data k d.1).sub (continuous_const (y := d.2))
  refine tendsto_zero_of_gram_tight ((h t).sub ((continuous_const (y := κ)).mul (h u)))
    (fun F ↦ ?_) (fun n hn z ↦ ?_) hδ
  · exact sub_eq_zero.mpr (law F)
  · rw [ntp_rk_output η T data t _ z hn, ntp_rk_output η T data u _ z hn]
    rfl

/-- Kernel regime under Runge–Kutta training: step `t` multiplies the residual on
its own sample `(x, y) = data t` by the stability polynomial at `-(2 η x²)`, up to
an error that vanishes in probability. Here `2 x²` is the fixed kernel. -/
theorem ntp_rk_kernel_regime (η : ℝ) (T : Tableau) (data : ℕ → ℝ × ℝ) (t : ℕ)
    {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n ↦ (drawLaw n).real {z |
      δ ≤ |(out (ntp η n) (rkTrain (ntp η n) T data (t + 1) (init (ntp η n) z)) (data t).1 -
          (data t).2) -
        T.stability (-(2 * η * (data t).1 ^ 2)) *
          (out (ntp η n) (rkTrain (ntp η n) T data t (init (ntp η n) z)) (data t).1 -
            (data t).2)|}) atTop (𝓝 0) := by
  refine ntp_rk_compare η T data (t + 1) t (data t) _ (fun F ↦ ?_) hδ
  simpa only [ntpCoef, two_mul] using rkStatsTrain_linear (ntpCoef η 0)
    (by simp [ntpCoef]) (by simp [ntpCoef]) (by simp [ntpCoef]) T data t F

/-- On one repeated sample the residual after `t` steps is the initial residual
times the `t`-th power of the same factor. -/
theorem ntp_rk_residual (η : ℝ) (T : Tableau) (d : ℝ × ℝ) (t : ℕ) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n ↦ (drawLaw n).real {z |
      δ ≤ |(out (ntp η n) (rkTrain (ntp η n) T (fun _ ↦ d) t (init (ntp η n) z)) d.1 - d.2) -
        T.stability (-(2 * η * d.1 ^ 2)) ^ t *
          (out (ntp η n) (init (ntp η n) z) d.1 - d.2)|}) atTop (𝓝 0) := by
  refine ntp_rk_compare η T (fun _ ↦ d) t 0 d (T.stability (-(2 * η * d.1 ^ 2)) ^ t)
    (fun F ↦ ?_) hδ
  simpa only [ntpCoef, two_mul, rkStatsTrain] using rkStatsTrain_residual (ntpCoef η 0)
    (by simp [ntpCoef]) (by simp [ntpCoef]) (by simp [ntpCoef]) T d t F

/-- The output after `t` steps is bounded in probability as the width grows. -/
theorem ntp_rk_bounded (η : ℝ) (T : Tableau) (data : ℕ → ℝ × ℝ) (t : ℕ) (x : ℝ)
    {ρ : ℝ} (hρ : 0 < ρ) :
    ∃ M : ℝ, ∀ᶠ n in atTop, (drawLaw n).real {z |
      M ≤ |out (ntp η n) (rkTrain (ntp η n) T data t (init (ntp η n) z)) x|} ≤ ρ := by
  let H := fun q : ℝ × ℝ × ℝ × ℝ ↦
    x * (rkStatsTrain (ntpCoef η q.2.2.2) T data t (q.1, q.2.1, q.2.2.1)).2.2
  let f := fun F ↦ H (1, 1, F, 0)
  have hH : Continuous H := continuous_ntp_rk η T data t x
  have hf : Continuous f := by
    unfold f
    fun_prop
  have close := tendsto_zero_of_tight (H := fun q ↦ H q - f q.2.2.1)
    (hH.sub (hf.comp continuous_snd.snd.fst)) (fun F ↦ sub_self _) one_pos
  obtain ⟨R, hR, tail⟩ := exists_bound (half_pos hρ)
  obtain ⟨M, bound⟩ := (isCompact_Icc (a := -R) (b := R)).bddAbove_image hf.abs.continuousOn
  refine ⟨M + 1, ?_⟩
  filter_upwards [eventually_ne_atTop 0, close.eventually (gt_mem_nhds (half_pos hρ))]
    with n hn rare
  have sub : {z : Net n | M + 1 ≤ |out (ntp η n)
      (rkTrain (ntp η n) T data t (init (ntp η n) z)) x|} ⊆
      {z | 1 ≤ |H ((gram z).1, (gram z).2.1, √n * (gram z).2.2, 1 / (n : ℝ)) -
        f (√n * (gram z).2.2)|} ∪ {z | R ≤ |√n * (gram z).2.2|} := by
    intro z hz
    rw [mem_ofPred_eq, ntp_rk_output η T data t x z hn] at hz
    apply or_iff_not_imp_right.mpr
    intro small
    rw [mem_ofPred_eq, not_le] at small
    have hF := abs_lt.mp small
    have le : |f (√n * (gram z).2.2)| ≤ M := bound ⟨_, ⟨hF.1.le, hF.2.le⟩, rfl⟩
    simp only [mem_ofPred_eq, H]
    refine le_trans ?_ (abs_sub_abs_le_abs_sub _ _)
    linarith
  have cross := (cross_tail hn (zero_lt_one.trans_le hR)).trans tail.le
  exact (measureReal_mono sub).trans ((measureReal_union_le _ _).trans
    ((add_le_add rare.le cross).trans_eq (add_halves ρ)))

/-! ## Feature movement -/

/-- The mean squared movement of the hidden features in one step, from the statistics
`S` before the step. -/
def rkMovement (c : Coef) (T : Tableau) (d : ℝ × ℝ) (S : ℝ × ℝ × ℝ) : ℝ :=
  let m := T.step (unitField c d S) (1, 0, 0, 1)
  (m.1 - 1) ^ 2 * S.1 + 2 * c.a₁ * (m.1 - 1) * m.2.1 * S.2.2 + c.a₂ * m.2.1 ^ 2 * S.2.1

theorem movement_rkStep (p : Param) (T : Tableau) (d : ℝ × ℝ) (θ : Net n) (hn : n ≠ 0)
    (hs : p.std ≠ 0) :
    movement θ (rkStep p T d θ) = rkMovement (coef p n) T d (stats p θ) := by
  rw [rkStep_unitMap p T d θ hn hs, rkMovement]
  generalize T.step (unitField (coef p n) d (stats p θ)) (1, 0, 0, 1) = m
  have diff : unitMap p m θ - θ = unitMap p (m.1 - 1, m.2.1, m.2.2.1, m.2.2.2 - 1) θ := by
    funext i
    apply Prod.ext <;> simp [unitMap] <;> ring
  change (stats p (unitMap p m θ - θ)).1 = _
  rw [diff, stats_unitMap p _ θ hn hs]
  rfl

/-- Movement depends continuously on the coefficients and the initial statistics. -/
theorem continuous_rkMovement {X : Type*} [TopologicalSpace X] {c : X → Coef}
    (hc : ContinuousCoef c) {S : X → ℝ × ℝ × ℝ} (hS : Continuous S)
    (T : Tableau) (d : ℝ × ℝ) :
    Continuous fun x ↦ rkMovement (c x) T d (S x) := by
  have hG : Continuous fun q : X × (ℝ × ℝ × ℝ × ℝ) ↦
      unitField (c q.1) d (S q.1) q.2 := by
    obtain ⟨-, -, -, -, h₅, h₆, h₇⟩ := hc
    have hk₁ := h₅.comp (continuous_fst (Y := ℝ × ℝ × ℝ × ℝ))
    have hk₂ := h₆.comp (continuous_fst (Y := ℝ × ℝ × ℝ × ℝ))
    have hr := h₇.comp (continuous_fst (Y := ℝ × ℝ × ℝ × ℝ))
    simp only [Function.comp_def] at hk₁ hk₂ hr
    simp only [unitField, lift]
    fun_prop
  have hm := continuous_step T (G := fun x ↦ unitField (c x) d (S x)) hG
    (continuous_const (y := (1, 0, 0, 1)))
  exact (continuous_lift hc ((hm.fst.sub continuous_const).prodMk hm.snd) hS).fst

/-- Under maximal update the mean squared movement of the hidden features in every step
converges in probability to a deterministic number. -/
theorem mup_rk_feature_movement (η : ℝ) (T : Tableau) (data : ℕ → ℝ × ℝ) (t : ℕ)
    {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n ↦ (drawLaw n).real {z |
      δ ≤ |movement (rkTrain (mup η n) T data t (init (mup η n) z))
          (rkTrain (mup η n) T data (t + 1) (init (mup η n) z)) -
        rkMovement (mupCoef η) T (data t) (mupRkLimit η T data t)|}) atTop (𝓝 0) := by
  have hc : ContinuousCoef (fun _ : ℝ × ℝ × ℝ ↦ mupCoef η) :=
    ⟨continuous_const, continuous_const, continuous_const, continuous_const,
      continuous_const, continuous_const, continuous_const⟩
  have cont := continuous_rkMovement hc (continuous_rkStatsTrain hc continuous_id T data t)
    T (data t)
  refine (tendsto_gram cont.continuousAt hδ).congr' ?_
  filter_upwards [eventually_ne_atTop 0] with n hn
  have hs : (mup η n).std ≠ 0 := by simp [mup, hn]
  have start (z : Net n) : stats (mup η n) (init (mup η n) z) = gram z :=
    mup_stats η data 0 z hn
  simp only [rkTrain, movement_rkStep _ _ _ _ hn hs, stats_rkTrain _ _ _ _ hn hs,
    coef_mup η hn, start, mupRkLimit, id_eq]

/-- If the squared input update and cross coefficients vanish, no step moves the features. -/
theorem rkMovement_zero (c : Coef) (ha : c.a₂ = 0) (hr : c.r = 0) (T : Tableau)
    (d : ℝ × ℝ) (S : ℝ × ℝ × ℝ) : rkMovement c T d S = 0 := by
  simp [rkMovement, unit_step_line c hr, ha]

/-- Under neural tangent the mean squared movement of the hidden features in every step
converges to zero in probability. -/
theorem ntp_rk_features_frozen (η : ℝ) (T : Tableau) (data : ℕ → ℝ × ℝ) (t : ℕ)
    {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n ↦ (drawLaw n).real {z |
      δ ≤ movement (rkTrain (ntp η n) T data t (init (ntp η n) z))
        (rkTrain (ntp η n) T data (t + 1) (init (ntp η n) z))}) atTop (𝓝 0) := by
  have hc : ContinuousCoef (fun q : ℝ × ℝ × ℝ × ℝ ↦ ntpCoef η q.2.2.2) := by
    simp only [ContinuousCoef, ntpCoef]
    exact ⟨by fun_prop, by fun_prop, by fun_prop, by fun_prop, continuous_const,
      continuous_const, by fun_prop⟩
  have hS : Continuous fun q : ℝ × ℝ × ℝ × ℝ ↦ (q.1, q.2.1, q.2.2.1) := by fun_prop
  have cont := continuous_rkMovement hc (continuous_rkStatsTrain hc hS T data t) T (data t)
  have lim := tendsto_zero_of_gram_tight cont
    (fun _ ↦ rkMovement_zero (ntpCoef η 0) (by simp [ntpCoef]) (by simp [ntpCoef]) T _ _)
    (O := fun n z ↦ movement (rkTrain (ntp η n) T data t (init (ntp η n) z))
      (rkTrain (ntp η n) T data (t + 1) (init (ntp η n) z))) (fun n hn z ↦ ?_) hδ
  · refine tendsto_of_subset lim (Eventually.of_forall fun n z hz ↦ ?_)
    simp only [mem_ofPred_eq] at hz ⊢
    exact hz.trans (le_abs_self _)
  · have hs : (ntp η n).std ≠ 0 := by simp [ntp]
    have start : stats (ntp η n) (init (ntp η n) z) =
        ((gram z).1, (gram z).2.1, √n * (gram z).2.2) := ntp_stats η data 0 z hn
    simp only [rkTrain, movement_rkStep _ _ _ _ hn hs, stats_rkTrain _ _ _ _ hn hs,
      coef_ntp η hn, start]

end JaxHPLean.MuP
