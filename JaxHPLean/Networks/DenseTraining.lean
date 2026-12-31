/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.IR.DenseExponents
public import JaxHPLean.Networks.Dense
public import JaxHPLean.Networks.DenseInitialization
public import Mathlib.Analysis.Calculus.Deriv.CompMul
public import JaxHPLean.Optimizers.RungeKutta

/-!
# Training a dense chain, and rescaling its weights

The declared training of any chain of the IR: half squared error, the actual
derivative of the loss in every weight, one learning rate per layer and any
explicit Runge–Kutta method.

`rescaling_invariance`: two chains whose layers differ only by rescaling the
weights (`Layer.sameScaling`, Eq. 5 of Yang and Hu, arXiv:2011.14522v3) compute the
same function at every layer, after every number of steps, from every draw. This
holds for every depth, for identity and ReLU layers, and at every width.
-/

@[expose] public section

noncomputable section
namespace JaxHPLean.FC
open JaxHPLean.RungeKutta

/-- All weights of a chain, by layer, row and column. Only the declared sizes are read. -/
abbrev Params := Nat → Nat → Nat → ℝ

/-- Replace one weight. -/
def Params.set (w : Params) (k i j : Nat) (t : ℝ) : Params :=
  Function.update w k (Function.update (w k) i (Function.update (w k i) j t))

/-- Half squared error on the sample `d = (input, target)`. -/
def trainLoss (net : Network) (n : Nat) (d : (Nat → ℝ) × (Nat → ℝ)) (w : Params) : ℝ :=
  (∑ i : Fin ((net.getLast?.map (·.output.size n)).getD 0), (eval net n w d.1 i - d.2 i) ^ 2) / 2

/-- A width exponent of layer `k`, and 0 beyond the last layer. -/
def exponentAt (net : Network) (f : Layer → Int) (k : Nat) : Int := (net[k]?.map f).getD 0

/-- The flow whose Euler step is SGD: minus the learning rate of the layer times the
derivative of the loss in that weight. -/
def trainField (net : Network) (n : Nat) (η : ℝ) (d : (Nat → ℝ) × (Nat → ℝ)) (w : Params) :
    Params := fun k i j ↦
  -(η * scale (exponentAt net Layer.rateExponent k) n *
    deriv (fun t ↦ trainLoss net n d (w.set k i j t)) (w k i j))

/-- The weights after `t` steps. `z` is the standard normal draw that the declared
standard deviations scale, and step `t` uses the sample `data t`. -/
def trained (net : Network) (T : Tableau) (η : ℝ) (data : Nat → (Nat → ℝ) × (Nat → ℝ)) (n : Nat)
    (z : Params) : Nat → Params
  | 0 => fun k i j ↦ scale (exponentAt net Layer.initStd k) n * z k i j
  | t + 1 => T.step (trainField net n η (data t)) (trained net T η data n z t)

/-- Removing unused stages and merging repeated stages preserves all trained weights, even
with changing data. -/
theorem trained_reduce (net : Network) (T : Tableau) (η : ℝ)
    (data : Nat → (Nat → ℝ) × (Nat → ℝ)) (n : Nat) (z : Params) (t : Nat) :
    trained net T.reduce η data n z t = trained net T η data n z t := by
  induction t with
  | zero => rfl
  | succ t ih => rw [trained, trained, ih, Tableau.reduce_step]

end JaxHPLean.FC

namespace JaxHPLean.Desiderata.Dense
open JaxHPLean.FC JaxHPLean.RungeKutta

/-- From every draw, after every number of steps and on every input, the two chains
compute the same values at every layer. -/
def TrainsAlike (net net' : Network) : Prop :=
  ∀ (T : Tableau) (η : ℝ) (data : Nat → (Nat → ℝ) × (Nat → ℝ)) (n : Nat), n ≠ 0 →
    ∀ (z : Params) (t k : Nat) (x : Nat → ℝ),
      eval (net.take k) n (trained net T η data n z t) x =
        eval (net'.take k) n (trained net' T η data n z t) x

end JaxHPLean.Desiderata.Dense

namespace JaxHPLean.FC
open JaxHPLean.RungeKutta

/-- Matching chains have matching heads and matching tails. -/
private theorem sameScalings_cons {l m : Layer} {ls ms : Network}
    (h : sameScalings (l :: ls) (m :: ms) = true) :
    l.sameScaling m = true ∧ sameScalings ls ms = true := by
  simp [sameScalings] at h ⊢
  exact ⟨h.2.1, h.1, h.2.2⟩

/-- The layer identities extend to the zero exponents beyond the end of the chain. -/
private theorem scaling_at {net net' : Network} (h : sameScalings net net' = true) (k : Nat) :
    let a := exponentAt net Layer.forward k - exponentAt net' Layer.forward k
    net[k]?.map Layer.output = net'[k]?.map Layer.output ∧
      exponentAt net' Layer.initStd k = a + exponentAt net Layer.initStd k ∧
      exponentAt net' Layer.rateExponent k = 2 * a + exponentAt net Layer.rateExponent k := by
  induction net generalizing net' k with
  | nil =>
    cases net' <;> simp [sameScalings, exponentAt] at *
  | cons l ls ih =>
    cases net' with
    | nil => simp [sameScalings] at h
    | cons m ms =>
      obtain ⟨hl, ht⟩ := sameScalings_cons h
      cases k with
      | zero =>
        simp [Layer.sameScaling] at hl
        simp [exponentAt, hl.1.1.1.2]
        omega
      | succ k => simpa [exponentAt] using ih ht k

/-- The forward multiplier absorbs the change of weights at every layer of a prefix. -/
private theorem eval_rescaled {net net' : Network} (h : sameScalings net net' = true)
    {n : Nat} (hn : n ≠ 0) (w w' : Params) (r k : Nat) (x : Nat → ℝ)
    (hw : ∀ a i j, w' (r + a) i j =
      scale (exponentAt net Layer.forward a - exponentAt net' Layer.forward a) n *
        w (r + a) i j) :
    evalFrom n w r (net.take k) x = evalFrom n w' r (net'.take k) x := by
  induction net generalizing net' r k x with
  | nil => cases net' <;> simp [sameScalings, evalFrom] at *
  | cons l ls ih =>
    cases net' with
    | nil => simp [sameScalings] at h
    | cons m ms =>
      obtain ⟨hl, ht⟩ := sameScalings_cons h
      cases k with
      | zero => rfl
      | succ k =>
        have layer : l.eval n (w r) x = m.eval n (w' r) x := by
          simp [Layer.sameScaling] at hl
          obtain ⟨⟨⟨⟨hi, ho⟩, ha⟩, -⟩, -⟩ := hl
          have e : ∀ i j, w' r i j = scale (l.forward - m.forward) n * w r i j := hw 0
          funext i
          unfold Layer.eval
          rw [hi, ho, ha]
          simp only [e, mul_assoc, ← Finset.mul_sum]
          rw [← mul_assoc, ← scale_add n hn, add_sub_cancel]
        rw [List.take_succ_cons, List.take_succ_cons, evalFrom, evalFrom, layer]
        apply ih ht
        intro a i j
        simpa [exponentAt, Nat.add_assoc, Nat.add_comm 1] using hw (a + 1) i j

/-- Multiply all coordinates in a layer by its change of scale. -/
private def rescale (c : Nat → ℝ) : Params →ₗ[ℝ] Params where
  toFun w k i j := c k * w k i j
  map_add' w v := by funext k i j; exact mul_add _ _ _
  map_smul' a w := by funext k i j; exact mul_left_comm _ _ _

/-- Rescaling one varying weight multiplies its loss derivative by the same factor. -/
private theorem field_rescaled {net net' : Network} {n : Nat} (η : ℝ)
    (d : (Nat → ℝ) × (Nat → ℝ)) (c : Nat → ℝ)
    (loss : ∀ w, trainLoss net n d w = trainLoss net' n d (rescale c w))
    (rate : ∀ k, scale (exponentAt net' Layer.rateExponent k) n =
      c k ^ 2 * scale (exponentAt net Layer.rateExponent k) n) (w : Params) :
    trainField net' n η d (rescale c w) = rescale c (trainField net n η d w) := by
  funext k i j
  let f := fun t ↦ trainLoss net' n d ((rescale c w).set k i j t)
  have e : (fun t ↦ trainLoss net n d (w.set k i j t)) = fun t ↦ f (c k * t) := by
    funext t
    rw [loss]
    apply congrArg (trainLoss net' n d)
    funext a b u
    simp only [Params.set, rescale, LinearMap.coe_mk, AddHom.coe_mk, Function.update_apply]
    by_cases ha : a = k <;> by_cases hb : b = i <;> simp [ha, hb, Function.update_apply,
      mul_ite]
  change -(η * _ * deriv f (c k * w k i j)) = c k * trainField net n η d w k i j
  rw [trainField, e, deriv_comp_mul_left, smul_eq_mul, rate]
  ring

/-- Training a rescaled chain gives the rescaled weights: at every step, the weights of
layer `k` of `net'` are those of `net` times `√n` to the difference of their forward
exponents. -/
theorem trained_rescaled {net net' : Network} (h : sameScalings net net' = true) (T : Tableau)
    (η : ℝ) (data : Nat → (Nat → ℝ) × (Nat → ℝ)) {n : Nat} (hn : n ≠ 0) (z : Params) (t : Nat) :
    trained net' T η data n z t = fun k i j ↦
      scale (exponentAt net Layer.forward k - exponentAt net' Layer.forward k) n *
        trained net T η data n z t k i j := by
  let a := fun i ↦ exponentAt net Layer.forward i - exponentAt net' Layer.forward i
  let c := fun i ↦ scale (a i) n
  have eval_take (w : Params) (u : Nat) (y : Nat → ℝ) :
      eval (net.take u) n w y = eval (net'.take u) n (rescale c w) y :=
    eval_rescaled h hn w _ 0 u y (by intro i; rw [Nat.zero_add]; intros; rfl)
  have len := beq_iff_eq.mp (Bool.and_eq_true_iff.mp h).1
  have loss (d) (w : Params) : trainLoss net n d w = trainLoss net' n d (rescale c w) := by
    have out := (scaling_at h (net.length - 1)).1
    have full := eval_take w net.length d.1
    rw [List.take_length, len, List.take_length] at full
    have size : net.getLast?.map (·.output.size n) = net'.getLast?.map (·.output.size n) := by
      rw [List.getLast?_eq_getElem?, List.getLast?_eq_getElem?, ← len]
      simpa only [Option.map_map, Function.comp_def] using congrArg (Option.map (Dim.size n)) out
    unfold trainLoss
    rw [size, full]
  have rate (i) : scale (exponentAt net' Layer.rateExponent i) n =
      c i ^ 2 * scale (exponentAt net Layer.rateExponent i) n := by
    rw [(scaling_at h i).2.2, scale_add n hn, scale_twice]
  change trained net' T η data n z t = rescale c (trained net T η data n z t)
  induction t with
  | zero =>
    funext i j b
    simp only [trained, (scaling_at h i).2.1, scale_add n hn, mul_assoc]
    rfl
  | succ u ih =>
    rw [trained, trained, ih, step_map (rescale c) (G := trainField net n η (data u))
      (θ := trained net T η data n z u) (fun v ↦ by
        rw [← map_add, field_rescaled η _ c (loss _) rate]), map_sub, add_sub_cancel]

/-- Rescaling the weights leaves training unchanged. -/
theorem rescaling_invariance {net net' : Network} (h : sameScalings net net' = true) :
    Desiderata.Dense.TrainsAlike net net' := by
  intro T η data n hn z t k x
  rw [trained_rescaled h T η data hn]
  exact eval_rescaled h hn _ _ 0 k x (by intro i; rw [Nat.zero_add]; intros; rfl)

end JaxHPLean.FC
