/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Model.Transformer
public import Mathlib.Analysis.Calculus.Deriv.Pi
public import Mathlib.Analysis.Calculus.ContDiff.Deriv

/-! The loss is differentiable along each trainable scalar coordinate, including
at a zero preactivation. This discharges the domain of the actual loss derivative
used by the optimizer. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer
open Filter Set CompleteP
open scoped Topology

theorem reluSq_deriv (x : ℝ) : HasDerivAt (fun y ↦ relu y ^ 2) (2 * relu x) x := by
  rcases lt_trichotomy x 0 with hx | rfl | hx
  · simp only [relu, max_eq_right hx.le, mul_zero]
    apply (hasDerivAt_const x (0 : ℝ)).congr_of_eventuallyEq
    filter_upwards [gt_mem_nhds hx] with y hy using by simp [max_eq_right hy.le]
  · have left : HasDerivWithinAt (fun y ↦ relu y ^ 2) 0 (Iic 0) 0 := by
      apply (hasDerivAt_const 0 (0 : ℝ)).hasDerivWithinAt.congr_of_mem
      · exact fun y hy ↦ by simp [relu, max_eq_right (mem_Iic.mp hy)]
      · simp
    have right : HasDerivWithinAt (fun y ↦ relu y ^ 2) 0 (Ici 0) 0 := by
      have d : HasDerivAt (fun y : ℝ ↦ y ^ 2) 0 0 := by simpa using! (hasDerivAt_id (0 : ℝ)).pow 2
      apply d.hasDerivWithinAt.congr_of_mem
      · exact fun y hy ↦ by simp [relu, max_eq_left (mem_Ici.mp hy)]
      · simp
    simpa [relu, Iic_union_Ici] using left.union right
  · simp only [relu, max_eq_left hx.le]
    have d : HasDerivAt (fun y : ℝ ↦ y ^ 2) (2 * x) x := by simpa using! (hasDerivAt_id x).pow 2
    apply d.congr_of_eventuallyEq
    filter_upwards [lt_mem_nhds hx] with y hy using by simp [max_eq_left hy.le]

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

theorem reluSq_contDiff : ContDiff ℝ 1 (fun x : ℝ ↦ relu x ^ 2) := by
  refine contDiff_one_iff_deriv.mpr ⟨fun x ↦ (reluSq_deriv x).differentiableAt, ?_⟩
  rw [show deriv (fun y : ℝ ↦ relu y ^ 2) = fun x ↦ 2 * relu x from
    funext fun x ↦ (reluSq_deriv x).deriv]
  unfold relu
  fun_prop

private theorem contDiff_average {ι : Type*} [Fintype ι] {f : E → ι → ℝ}
    (hf : ∀ i, ContDiff ℝ 1 (fun r ↦ f r i)) :
    ContDiff ℝ 1 (fun r ↦ average (f r)) := by unfold average; fun_prop

private theorem contDiff_affine {ι ο : Type*} [Fintype ι] {w : E → ο → ι → ℝ}
    {b : E → ο → ℝ} {x : E → ι → ℝ} (hw : ∀ i j, ContDiff ℝ 1 (fun r ↦ w r i j))
    (hb : ∀ i, ContDiff ℝ 1 (fun r ↦ b r i)) (hx : ∀ i, ContDiff ℝ 1 (fun r ↦ x r i))
    (i : ο) : ContDiff ℝ 1 (fun r ↦ affine (w r) (b r) (x r) i) := by unfold affine; fun_prop

private theorem contDiff_attend {T : ℕ} (t : Fin T) {score value : E → Fin T → ℝ}
    (hs : ∀ k, ContDiff ℝ 1 (fun r ↦ score r k))
    (hv : ∀ k, ContDiff ℝ 1 (fun r ↦ value r k)) :
    ContDiff ℝ 1 (fun r ↦ attend t (score r) (value r)) := by
  unfold attend
  exact (ContDiff.sum (fun k _ ↦ (hs k).exp.mul (hv k))).div
    (ContDiff.sum fun k _ ↦ (hs k).exp) (fun z ↦ (partition_pos t (score z)).ne')

variable {s : Shape} {T : ℕ} {θ : E → Weights s}
/-- A family of weights `θ : E → Weights s` that is C¹ in every coordinate. The forward pass along
such a family is C¹ in the family parameter. -/
abbrev ContDiffWeights (θ : E → Weights s) :=
  ∀ p, ContDiff ℝ 1 (fun r ↦ θ r p)

theorem contDiff_normalize (r : Recipe) (hθ : ContDiffWeights θ) (site : NormSite s)
    {x : E → Channel s → ℝ} (hx : ∀ i, ContDiff ℝ 1 (fun a ↦ x a i)) (i : Channel s) :
    ContDiff ℝ 1 (fun a ↦ normalize r (θ a) site (x a) i) := by
  let c := fun a i ↦ x a i - average (x a)
  have dc (i) : ContDiff ℝ 1 (fun a ↦ c a i) := (hx i).sub (contDiff_average hx)
  have dv := contDiff_average (fun i ↦ (dc i).pow 2)
  have pos (z : E) : 0 < average (fun j ↦ c z j ^ 2) + r.normEps := by
    apply add_pos_of_nonneg_of_pos _ r.normEps_pos
    unfold average
    positivity
  exact (((hθ _).mul (dc i)).div ((dv.add contDiff_const).sqrt (fun z ↦ (pos z).ne'))
    (fun z ↦ (Real.sqrt_pos.mpr (pos z)).ne')).add (hθ _)

theorem contDiff_headValue (hθ : ContDiffWeights θ) (l : Layer s) (sl : Fin s.heads → ℝ)
    {x : E → Stream s T} (hx : ∀ k i, ContDiff ℝ 1 (fun a ↦ x a k i)) (t j) :
    ContDiff ℝ 1 (fun a ↦ headValue sl t (project (θ a) l .query (x a t))
      (fun k ↦ project (θ a) l .key (x a k)) (fun k ↦ project (θ a) l .value (x a k)) j) := by
  have proj (p : Projection) (k : Fin T) (i : Channel s) :=
    contDiff_affine (fun i j ↦ hθ (.attn l p i j)) (fun i ↦ hθ (.attnBias l p i)) (hx k) i
  apply contDiff_attend
  · intro k
    exact ((ContDiff.sum fun d _ ↦
      (proj .query t (j.1, d)).mul (proj .key k (j.1, d))).div_const _).add contDiff_const
  · exact fun k ↦ proj .value k j

theorem contDiff_attention (hθ : ContDiffWeights θ) (l : Layer s) (sl : Fin s.heads → ℝ)
    {x : E → Stream s T} (hx : ∀ k i, ContDiff ℝ 1 (fun a ↦ x a k i)) (t i) :
    ContDiff ℝ 1 (fun a ↦ attention (θ a) l sl (x a) t i) :=
  contDiff_affine (fun _ _ ↦ hθ _) (fun _ ↦ hθ _) (contDiff_headValue hθ l sl hx t) i

theorem contDiff_mlp (hθ : ContDiffWeights θ) (l : Layer s) {x : E → Channel s → ℝ}
    (hx : ∀ i, ContDiff ℝ 1 (fun a ↦ x a i)) (i) :
    ContDiff ℝ 1 (fun a ↦ mlp (θ a) l (x a) i) := by
  unfold mlp
  apply contDiff_affine (fun _ _ ↦ hθ _) (fun _ ↦ hθ _)
  intro j
  exact reluSq_contDiff.comp
    (contDiff_affine (fun _ _ ↦ hθ _) (fun _ ↦ hθ _) hx j)

theorem contDiff_block (r : Recipe) (hθ : ContDiffWeights θ) (l : Layer s)
    (sl : Fin s.heads → ℝ) {x : E → Stream s T} (hx : ∀ t i, ContDiff ℝ 1 (fun a ↦ x a t i))
        (t i) :
    ContDiff ℝ 1 (fun a ↦ block r (θ a) sl l (x a) t i) := by
  unfold block
  dsimp only
  have att (t i) :=
    contDiff_attention hθ l sl (fun k ↦ contDiff_normalize r hθ (.attention l) (hx k)) t i
  have mid (t i) := (hx t i).add ((contDiff_const
    (c := multiplier (widthRatio r s) (depthRatio r s) .attentionResidual)).mul (att t i))
  exact (mid t i).add (contDiff_const.mul (contDiff_mlp hθ l
    (contDiff_normalize r hθ (.mlp l) (mid t)) i))

theorem logits_contDiff (r : Recipe) (hθ : ∀ p, ContDiff ℝ 1 (fun a ↦ θ a p))
    (sl : Fin s.heads → ℝ) (tokens : Fin T → Token s) (t : Fin T) (v : Token s) :
    ContDiff ℝ 1 (fun a ↦ logits r (θ a) sl tokens t v) := by
  have stack (layers : List (Layer s)) (x : E → Stream s T)
      (hx : ∀ t i, ContDiff ℝ 1 (fun a ↦ x a t i)) (k i) :
      ContDiff ℝ 1 (fun a ↦ (layers.foldl (fun h l ↦ block r (θ a) sl l h) (x a)) k i) := by
    induction layers generalizing x with
    | nil => exact hx k i
    | cons l rest ih => exact ih _ (contDiff_block r hθ l sl hx)
  unfold logits features
  apply contDiff_const.mul
  apply ContDiff.sum
  intro i _
  exact (hθ _).mul (contDiff_normalize r hθ .final (fun j ↦
      stack _ _ (fun k c ↦ hθ (.embed (tokens k) c)) t j) i)

theorem logits_differentiable {z : E} (r : Recipe) (hθ : ∀ p, DifferentiableAt ℝ (fun a ↦ θ a p) z)
    (sl : Fin s.heads → ℝ) (tokens : Fin T → Token s) (t : Fin T) (v : Token s) :
    DifferentiableAt ℝ (fun a ↦ logits r (θ a) sl tokens t v) z :=
  ((logits_contDiff r (θ := id) (fun p ↦ contDiff_apply _ _ p) sl tokens t v).differentiable
    (by decide)).differentiableAt.comp z (differentiableAt_pi.mpr hθ)

theorem loss_contDiff {B T : ℕ+} (r : Recipe) (sl : Fin s.heads → ℝ)
    (inputs targets : Batch s B T) : ContDiff ℝ 1 (fun θ ↦ loss r θ sl inputs targets) := by
  unfold loss
  apply contDiff_average
  intro b
  apply contDiff_average
  intro t
  have score := logits_contDiff r (θ := id) (fun p ↦ contDiff_apply _ _ p) sl (inputs b) t
  exact ((ContDiff.sum fun v _ ↦ (score v).exp).log
    (fun _ ↦ (Finset.sum_pos (fun _ _ ↦ Real.exp_pos _) Finset.univ_nonempty).ne')).sub (score _)

theorem loss_differentiable {B T : ℕ+} (r : Recipe) (sl : Fin s.heads → ℝ)
    (inputs targets : Batch s B T) : Differentiable ℝ (fun θ ↦ loss r θ sl inputs targets) :=
  (loss_contDiff r sl inputs targets).differentiable (by decide)

theorem gradient_eq_fderiv {f : Weights s → ℝ} (θ : Weights s) (hf : DifferentiableAt ℝ f θ)
    (p : Parameter s) : gradient f θ p = fderiv ℝ f θ (Pi.single p 1) := by
  have d : HasFDerivAt f (fderiv ℝ f θ) (Function.update θ p (θ p)) := by simpa using hf.hasFDerivAt
  exact (d.comp_hasDerivAt (θ p) (hasDerivAt_update θ p (θ p))).deriv

/-- Coordinate gradients vary continuously, including when a ReLU gate changes sign. -/
theorem gradient_continuous {f : Weights s → ℝ} (hf : ContDiff ℝ 1 f) (p : Parameter s) :
    Continuous (fun θ ↦ gradient f θ p) := by
  simp_rw [fun θ ↦ gradient_eq_fderiv θ (hf.differentiable (by decide) θ) p]
  exact (hf.continuous_fderiv_apply (by decide)).comp (continuous_id.prodMk continuous_const)

theorem group_epsilon_pos (r : Recipe) (rate decay : ℝ) {ε finalε : ℝ} (he : 0 < ε)
    (hf : 0 < finalε)
    (p : Parameter s) : 0 < (group r rate ε finalε decay p).epsilon := by
  cases p <;> (try cases ‹NormSite s›) <;>
    simp [group, multiplier, widthRatio, depthRatio] <;> positivity

/-- Continuity of the actual first training step in its initial weights. -/
theorem first_weights_continuous {B T : ℕ+} (r : Recipe) (sl : Fin s.heads → ℝ)
    (inputs targets : ℕ → Batch s B T) (rate : ℕ → ℝ) {ε finalε β₁ β₂ : ℝ} (decay : ℝ)
    (he : 0 < ε) (hf : 0 < finalε) (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    Continuous (fun θ p ↦ (train r θ sl inputs targets rate ε finalε decay β₁ β₂ 1 p).weight) := by
  apply continuous_pi
  intro p
  let gp := group r (rate 0) ε finalε decay p
  have pos : 0 < gp.epsilon := group_epsilon_pos r _ _ he hf p
  let g := fun θ ↦ gradient (fun w ↦ loss r w sl (inputs 0) (targets 0)) θ p
  have cg : Continuous g := gradient_continuous (loss_contDiff r sl _ _) p
  simp only [train, AdamW.train, one_mul, AdamW.first_step h₁ h₂]
  exact (continuous_const.mul (continuous_apply p)).sub
    (continuous_const.mul (cg.div (cg.abs.add continuous_const) fun θ ↦
        (add_pos_of_nonneg_of_pos (abs_nonneg (g θ)) pos).ne'))

theorem gradient_hasDerivAt {B T : ℕ+} (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (inputs targets : Batch s B T) (p : Parameter s) :
    HasDerivAt (fun z ↦ loss r (Function.update θ p z) sl inputs targets)
      (gradient (fun w ↦ loss r w sl inputs targets) θ p) (θ p) :=
  ((loss_differentiable r sl inputs targets).differentiableAt.comp (θ p)
    (hasDerivAt_update θ p (θ p)).differentiableAt).hasDerivAt

end JaxHPLean.Transformer
