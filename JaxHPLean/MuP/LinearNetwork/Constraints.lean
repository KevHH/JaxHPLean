/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.MuP.LinearNetwork.DenseBridge
public import JaxHPLean.MuP.LinearNetwork.RungeKutta
public import JaxHPLean.Networks.DenseTraining

/-!
# The desiderata of the scalar model: one hidden identity layer

Each constraint is a proposition about the IR network of a `ScalarSpec`, trained
by an explicit Runge–Kutta method `T` at base rate `η` on one repeated sample
`d = (input, target)`, from the declared Gaussian initialization. The loss and
its derivative are those of `DenseBridge.lean`. `trains_as` shows that this model
is the declared network, trained as `DenseTraining.lean` defines it for every
chain. `Desiderata.lean` states the results for that network, and is what a
certificate uses.
-/

@[expose] public section

noncomputable section
namespace JaxHPLean.FC
open MeasureTheory ProbabilityTheory Filter Set
open JaxHPLean.RungeKutta
open scoped Topology

/-- Runge–Kutta training on the IR loss, on the repeated sample `d`. -/
def ScalarSpec.rkTrain (s : ScalarSpec) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) {n : Nat} :
    Nat → MuP.Net n → MuP.Net n
  | 0, θ => θ
  | t + 1, θ => T.step (fun θ ↦ s.step η d θ - θ) (s.rkTrain T η d t θ)

/-- The weights after `t` steps, from the standard normal draw `z`. -/
def ScalarSpec.weights (s : ScalarSpec) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) (t : Nat) {n : Nat}
    (z : MuP.Net n) : MuP.Net n := s.rkTrain T η d t (MuP.init (s.param η n) z)

/-- The network output at `x` after `t` steps. -/
def ScalarSpec.output (s : ScalarSpec) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) (t : Nat) (x : ℝ)
    {n : Nat} (z : MuP.Net n) : ℝ :=
  eval s.network n (scalarWeights (s.weights T η d t z)) (fun _ ↦ x) 0

/-- After some number of steps the output leaves every bounded set as the width grows. -/
def ScalarSpec.Explodes (s : ScalarSpec) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) : Prop :=
  ∃ t x, ∀ M : ℝ, Tendsto (fun n ↦ (MuP.drawLaw n).real {z | |s.output T η d t x z| ≤ M})
    atTop (𝓝 0)

/-- After any number of steps the output is bounded in probability as the width grows. -/
def ScalarSpec.Bounded (s : ScalarSpec) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) : Prop :=
  ∀ (t : Nat) (x ρ : ℝ), 0 < ρ →
    ∃ M : ℝ, ∀ᶠ n in atTop, (MuP.drawLaw n).real {z | M ≤ |s.output T η d t x z|} ≤ ρ

/-- Fixed residual factor. Every step multiplies the residual on the sample by the fixed
number `κ`, up to an error that vanishes in probability as the width grows. -/
def ScalarSpec.ResidualFactor (s : ScalarSpec) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) (κ : ℝ) : Prop :=
  ∀ (t : Nat) (δ : ℝ), 0 < δ → Tendsto (fun n ↦ (MuP.drawLaw n).real {z |
    δ ≤ |(s.output T η d t d.1 z - d.2) - κ ^ t * (s.output T η d 0 d.1 z - d.2)|}) atTop (𝓝 0)

/-- The mean squared movement of the hidden features at the first step converges
to a positive number. -/
def ScalarSpec.FeaturesMove (s : ScalarSpec) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) : Prop :=
  ∃ m > (0 : ℝ), ∀ δ > (0 : ℝ), Tendsto (fun n ↦ (MuP.drawLaw n).real {z |
    δ ≤ |MuP.movement (s.weights T η d 0 z) (s.weights T η d 1 z) - m|}) atTop (𝓝 0)

/-- The mean squared movement of the hidden features vanishes at every step. -/
def ScalarSpec.FeaturesFrozen (s : ScalarSpec) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) : Prop :=
  ∀ (t : Nat), ∀ δ > (0 : ℝ), Tendsto (fun n ↦ (MuP.drawLaw n).real {z |
    δ ≤ MuP.movement (s.weights T η d t z) (s.weights T η d (t + 1) z)}) atTop (𝓝 0)

/-- Training the scalar network gives the same weights as training the linear model. -/
theorem scalar_weights (s : ScalarSpec) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) (t : Nat)
    {n : Nat} (z : MuP.Net n) :
    s.weights T η d t z = MuP.rkTrain (s.param η n) T (fun _ ↦ d) t
      (MuP.init (s.param η n) z) := by
  unfold ScalarSpec.weights
  induction t with
  | zero => rfl
  | succ t ih =>
    simp only [ScalarSpec.rkTrain, scalar_step, ih]
    rfl

/-- Evaluating the trained scalar network gives the output of the linear model. -/
theorem scalar_output (s : ScalarSpec) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) (t : Nat)
    (x : ℝ) {n : Nat} (z : MuP.Net n) :
    s.output T η d t x z = MuP.out (s.param η n)
      (MuP.rkTrain (s.param η n) T (fun _ ↦ d) t (MuP.init (s.param η n) z)) x := by
  rw [ScalarSpec.output, scalar_eval s η, scalar_weights]

/-! ## Standard -/

theorem sp_explodes (η : ℝ) (d : ℝ × ℝ) (hη : η ≠ 0) (hx : d.1 ≠ 0) :
    (spec .standard).Explodes euler η d := by
  refine ⟨1, 1, fun M ↦ ?_⟩
  simpa only [scalar_output, param_standard, MuP.rkTrain_euler, MuP.train] using
    MuP.sp_unstable η d 1 hη hx one_ne_zero M

/-! ## The declared network and the scalar model -/

/-- The declared chain `net`, trained as `DenseTraining.lean` defines it for every chain,
is the scalar model `s`: from every draw, after every number of steps and on every
input, the outputs agree and so do the hidden features. -/
def TrainsAs (net : Network) (s : ScalarSpec) : Prop :=
  ∀ (T : Tableau) (η : ℝ) (d : ℝ × ℝ) (n : Nat), n ≠ 0 → ∀ (z : MuP.Net n) (t : Nat) (x : ℝ),
    let w := trained net T η (fun _ ↦ (fun _ ↦ d.1, fun _ ↦ d.2)) n (scalarWeights z) t
    eval net n w (fun _ ↦ x) 0 = s.output T η d t x z ∧
      ∀ i : Fin n, eval (net.take 1) n w (fun _ ↦ x) i = x * (s.weights T η d t z i).1

/-- Read the two weights used by each hidden unit, ignoring all padding. -/
private def readWeights (n : Nat) : Params →ₗ[ℝ] MuP.Net n where
  toFun w i := (w 0 i 0, w 1 0 i)
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

/-- Reading the active weights preserves the scalar output. -/
private theorem eval_readWeights (s : ScalarSpec) (n : Nat) (w : Params) (x : ℝ) :
    eval s.network n w (fun _ ↦ x) 0 =
      eval s.network n (scalarWeights (readWeights n w)) (fun _ ↦ x) 0 := by
  simp [eval, evalFrom, ScalarSpec.network, Layer.eval, Dim.size, scalarWeights, readWeights]

/-- Reading the active weights carries the dense loss gradient to the scalar gradient. -/
private theorem read_field (s : ScalarSpec) (n : Nat) (η : ℝ) (d : ℝ × ℝ) (w : Params) :
    readWeights n (trainField s.network n η (fun _ ↦ d.1, fun _ ↦ d.2) w) =
      s.step η d (readWeights n w) - readWeights n w := by
  have loss (v : Params) :
      trainLoss s.network n (fun _ ↦ d.1, fun _ ↦ d.2) v = s.loss (readWeights n v) d := by
    change (∑ i : Fin 1, (eval s.network n v (fun _ ↦ d.1) i - d.2) ^ 2) / 2 = _
    rw [Fin.sum_univ_one, Fin.val_zero, eval_readWeights]
    rfl
  funext i
  have input (t : ℝ) : readWeights n (w.set 0 i 0 t) =
      Function.update (readWeights n w) i (t, w 1 0 i) := by
    funext j
    by_cases hj : j = i <;> simp [readWeights, Params.set, hj, Function.update_apply,
      ← Fin.ext_iff]
  have output (t : ℝ) : readWeights n (w.set 1 0 i t) =
      Function.update (readWeights n w) i (w 0 i 0, t) := by
    funext j
    by_cases hj : j = i <;> simp [readWeights, Params.set, hj, Function.update_apply,
      ← Fin.ext_iff]
  change (trainField _ _ _ _ w 0 i 0, trainField _ _ _ _ w 1 0 i) = _
  simp only [trainField, loss, input, output, ScalarSpec.step, Pi.sub_apply]
  simp [readWeights, exponentAt, ScalarSpec.network]

/-- The active dense weights follow the scalar recursion from initialization onward. -/
private theorem read_trained (s : ScalarSpec) (T : Tableau) (η : ℝ) (d : ℝ × ℝ)
    {n : Nat} (z : MuP.Net n) (t : Nat) :
    readWeights n (trained s.network T η (fun _ ↦ (fun _ ↦ d.1, fun _ ↦ d.2)) n
      (scalarWeights z) t) = s.weights T η d t z := by
  unfold ScalarSpec.weights
  induction t with
  | zero =>
    funext i
    simp [trained, readWeights, ScalarSpec.rkTrain, MuP.init, scalarWeights, exponentAt,
      ScalarSpec.network, ScalarSpec.param, scale]
  | succ t ih =>
    rw [trained, ScalarSpec.rkTrain, ← ih]
    generalize trained _ _ _ _ _ _ _ = w
    have e := step_map (readWeights n) (θ := w) (φ := readWeights n w)
      (G := trainField s.network n η (fun _ ↦ d.1, fun _ ↦ d.2))
      (H := fun θ ↦ s.step η d θ - θ) (fun v ↦ by rw [← map_add, read_field]) T
    rw [map_sub, add_sub_cancel] at e
    exact e.symm

/-- A chain that equals the scalar model up to rescaling the weights trains as that model. -/
theorem trains_as {net : Network} {s : ScalarSpec} (h : sameScalings net s.network = true) :
    TrainsAs net s := by
  intro T η d n hn z t x
  have same k := rescaling_invariance h T η (fun _ ↦ (fun _ ↦ d.1, fun _ ↦ d.2)) n hn
    (scalarWeights z) t k (fun _ ↦ x)
  have full := same net.length
  have len := beq_iff_eq.mp (Bool.and_eq_true_iff.mp h).1
  rw [List.take_length, len, List.take_length] at full
  constructor
  · rw [full, eval_readWeights, read_trained]
    rfl
  · intro i
    rw [same 1, ← read_trained]
    simp [ScalarSpec.network, eval, evalFrom, Layer.eval, Dim.size, Activation.eval,
      scale, readWeights, mul_comm]
    erw [Finset.card_univ, Fintype.card_fin]
    simp

end JaxHPLean.FC
