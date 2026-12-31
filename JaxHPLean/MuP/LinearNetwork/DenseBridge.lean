/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.IR.ScalarModel
public import JaxHPLean.Networks.Dense
public import JaxHPLean.MuP.LinearNetwork.Theory

/-! Semantic bridge for one hidden identity layer and scalar input/output.
The SGD step differentiates the IR loss; the bridge then reuses Gaussian moment
and concentration proofs. No Tensor Programs theorem is assumed. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.FC
open MeasureTheory ProbabilityTheory Filter
open scoped Topology

/-- The scalar model that `net` literally is, if any: two identity layers from size 1 to the width
and back, the first with unit multiplier and unit standard deviation. Unlike
`ScalarSpec.ofChain`, it allows no rescaling of the weights. -/
def lowerScalar (net : Network) : Option ScalarSpec :=
  match net with
  | [a, b] =>
    if a.input = .fixed 1 ∧ a.output = .width ∧ a.activation = .identity ∧
        a.forward = 0 ∧ a.initStd = 0 ∧ b.input = .width ∧ b.output = .fixed 1 ∧
        b.activation = .identity then
      some ⟨b.forward, b.initStd, a.rateExponent, b.rateExponent⟩
    else none
  | _ => none

theorem lowerScalar_sound {net : Network} {s : ScalarSpec}
    (h : lowerScalar net = some s) : net = s.network := by
  rcases net with _ | ⟨a, rest⟩
  · simp [lowerScalar] at h
  rcases rest with _ | ⟨b, rest⟩
  · simp [lowerScalar] at h
  rcases rest with _ | ⟨c, rest⟩
  · rcases a with ⟨ai, ao, aa, af, ast, alr⟩
    rcases b with ⟨bi, bo, ba, bf, bst, blr⟩
    simp only [lowerScalar] at h
    split at h
    · rename_i cond
      rcases cond with ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
      cases h
      rfl
    · contradiction
  · simp [lowerScalar] at h

/-- The parametrization of the linear network that the scalar model has at width `n` and base
rate `η`: multiplier `√n ^ forward`, output standard deviation `√n ^ initStd`, and rates
`η √n ^ lrIn` and `η √n ^ lrOut`. -/
def ScalarSpec.param (s : ScalarSpec) (η : ℝ) (n : Nat) : MuP.Param :=
  ⟨scale s.forward n, scale s.initStd n,
   η * scale s.lrIn n, η * scale s.lrOut n⟩

/-- The weights of the linear network as the matrices of the IR chain: layer 0 is the column of
input weights, every later layer the row of output weights, continued by zeros. -/
def scalarWeights {n : Nat} (θ : MuP.Net n) : Nat → Nat → Nat → ℝ
  | 0, i, _ => if h : i < n then (θ ⟨i, h⟩).1 else 0
  | _ + 1, _, j => if h : j < n then (θ ⟨j, h⟩).2 else 0

theorem scalar_eval (s : ScalarSpec) (η : ℝ) {n : Nat} (θ : MuP.Net n) (x : ℝ) :
    eval s.network n (scalarWeights θ) (fun _ ↦ x) 0 =
      MuP.out (s.param η n) θ x := by
  simp [eval, evalFrom, ScalarSpec.network, Layer.eval, Dim.size,
    Activation.eval, scalarWeights, scale, ScalarSpec.param, MuP.out]
  rw [Finset.mul_sum, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  erw [Finset.card_univ, Fintype.card_fin]
  ring

/-- Half the squared error of the IR chain `s.network` with weights `θ` on the sample
`d = (input, target)`. -/
def ScalarSpec.loss (s : ScalarSpec) {n : Nat} (θ : MuP.Net n) (d : ℝ × ℝ) : ℝ :=
  (eval s.network n (scalarWeights θ) (fun _ ↦ d.1) 0 - d.2) ^ 2 / 2

theorem scalar_loss (s : ScalarSpec) (η : ℝ) {n : Nat} (θ : MuP.Net n) (d : ℝ × ℝ) :
    s.loss θ d = MuP.loss (s.param η n) θ d := by
  rw [ScalarSpec.loss, scalar_eval s η]
  rfl

/-- One SGD step on the IR loss: each weight moves against the derivative of `ScalarSpec.loss` in
that weight, at rate `η √n ^ lrIn` or `η √n ^ lrOut`. It equals `MuP.step` (`scalar_step`). -/
def ScalarSpec.step (s : ScalarSpec) (η : ℝ) {n : Nat} (d : ℝ × ℝ)
    (θ : MuP.Net n) : MuP.Net n := fun i ↦
  ((θ i).1 - η * scale s.lrIn n *
    deriv (fun t ↦ s.loss (Function.update θ i (t, (θ i).2)) d) (θ i).1,
   (θ i).2 - η * scale s.lrOut n *
    deriv (fun t ↦ s.loss (Function.update θ i ((θ i).1, t)) d) (θ i).2)

theorem scalar_step (s : ScalarSpec) (η : ℝ) {n : Nat} (d : ℝ × ℝ) (θ : MuP.Net n) :
    s.step η d θ = MuP.step (s.param η n) d θ := by
  funext i
  dsimp only [ScalarSpec.step, MuP.step, ScalarSpec.param]
  simp only [scalar_loss s η]
  rfl

/-- Online SGD on the IR loss: step `t` uses the sample `data t`. -/
def ScalarSpec.train (s : ScalarSpec) (η : ℝ) (data : Nat → ℝ × ℝ) {n : Nat} :
    Nat → MuP.Net n → MuP.Net n
  | 0, θ => θ
  | t + 1, θ => s.step η (data t) (s.train η data t θ)

theorem scalar_train (s : ScalarSpec) (η : ℝ) (data : Nat → ℝ × ℝ) {n : Nat}
    (t : Nat) (θ : MuP.Net n) : s.train η data t θ = MuP.train (s.param η n) data t θ := by
  induction t with
  | zero => rfl
  | succ t ih => rw [ScalarSpec.train, scalar_step, ih]; rfl

/-- The exponents of the scalar model under each recipe; its chain is `scalar r`
(`spec_network`). -/
def spec : Recipe → ScalarSpec
  | .standard => ⟨0, -1, 0, 0⟩
  | .maximalUpdate => ⟨0, -2, 2, -2⟩
  | .neuralTangent => ⟨-1, 0, 0, 0⟩

theorem spec_network (r : Recipe) : (spec r).network = scalar r := by
  cases r <;> rfl

theorem param_standard (η : ℝ) (n : Nat) : (spec .standard).param η n = MuP.sp η n := by
  simp [spec, ScalarSpec.param, scale, MuP.sp]

theorem param_mup (η : ℝ) (n : Nat) : (spec .maximalUpdate).param η n = MuP.mup η n := by
  simp [spec, ScalarSpec.param, scale, MuP.mup, zpow_ofNat, zpow_neg,
    Real.sq_sqrt (Nat.cast_nonneg n), div_eq_mul_inv]

theorem param_nt (η : ℝ) (n : Nat) : (spec .neuralTangent).param η n = MuP.ntp η n := by
  simp [spec, ScalarSpec.param, scale, MuP.ntp]

/-- Prediction after SGD on the IR loss, from the declared Gaussian initialization. -/
def prediction (s : ScalarSpec) (η : ℝ) (data : Nat → ℝ × ℝ) (t : Nat)
    {n : Nat} (z : MuP.Net n) (x : ℝ) : ℝ :=
  eval s.network n (scalarWeights (s.train η data t (MuP.init (s.param η n) z)))
    (fun _ ↦ x) 0

theorem prediction_eq (s : ScalarSpec) (η : ℝ) (data : Nat → ℝ × ℝ) (t : Nat)
    {n : Nat} (z : MuP.Net n) (x : ℝ) :
    prediction s η data t z x =
      MuP.out (s.param η n) (MuP.train (s.param η n) data t (MuP.init (s.param η n) z)) x := by
  rw [prediction, scalar_eval s η, scalar_train]

/-- A certificate asserts lowering equality and actual probability statements.
Here the accepted maximal-update scalar model has a finite-step output limit. -/
theorem mup_training_certificate (net : Network)
    (h : lowerScalar net = some (spec .maximalUpdate)) (η : ℝ)
    (data : Nat → ℝ × ℝ) (t : Nat) (x : ℝ) {δ : ℝ} (hδ : 0 < δ) :
    net = (spec .maximalUpdate).network ∧
    Tendsto (fun n ↦ (MuP.drawLaw n).real {z |
      δ ≤ |prediction (spec .maximalUpdate) η data t z x -
        x * (MuP.mupLimit η data t).2.2|}) atTop (𝓝 0) := by
  refine ⟨lowerScalar_sound h, ?_⟩
  simpa only [prediction_eq, param_mup] using MuP.mup_training_limit η data t x hδ

/-- Fixed-rate SP divergence is a one-step statement requiring nonzero rate and
training/test input. SP recipe recognition alone does not assert instability. -/
theorem sp_instability_certificate (net : Network)
    (h : lowerScalar net = some (spec .standard)) (η : ℝ) (d : ℝ × ℝ) (x : ℝ)
    (hη : η ≠ 0) (hd : d.1 ≠ 0) (hx : x ≠ 0) (M : ℝ) :
    net = (spec .standard).network ∧
    Tendsto (fun n ↦ (MuP.drawLaw n).real {z |
      |prediction (spec .standard) η (fun _ ↦ d) 1 z x| ≤ M}) atTop (𝓝 0) := by
  refine ⟨lowerScalar_sound h, ?_⟩
  simpa only [prediction_eq, param_standard, MuP.train] using
    MuP.sp_unstable η d x hη hd hx M

end JaxHPLean.FC
