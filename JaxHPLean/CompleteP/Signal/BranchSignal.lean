/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Initialization.TransformerStack
public import JaxHPLean.CompleteP.Model.GroupDescent

/-! Propagation of a real parameter derivative through a stack of fresh branches.
A fresh Gaussian output row cannot erase a nonzero channel contrast exactly. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory
open scoped NNReal
variable {s : Shape} {T : ℕ}

/-- Replace selected Gaussian coordinates by an independent draw and then
condition on the fixed coordinates. Only the tested event needs measurability. -/
theorem refresh_ae (r : Recipe) (v : ℝ≥0) (pick : Parameter s → Bool) {P : Weights s → Prop}
    (meas : MeasurableSet {θ | P θ})
    (inner : ∀ᵐ θ ∂standardLaw s r v, ∀ᵐ ζ ∂standardLaw s r v, P (refresh pick θ ζ)) :
    ∀ᵐ θ ∂standardLaw s r v, P θ := by
  have mp := refresh_preserves (marginal (s := s) r v (Measure.dirac 1)) pick
  exact (mp.hasLaw.ae_iff (measurableSet_setOfPred.mp meas)).mp
    ((Measure.ae_prod_iff_ae_ae (mp.measurable meas)).mpr inner)

/-- A dot product with a fresh nondegenerate Gaussian row has no point masses
when any coefficient is nonzero. If all coefficients vanish the offset survives. -/
theorem fresh_row_ne {ι : Type*} [Fintype ι] [Nonempty ι] (r : Recipe) (v u : ℝ≥0) (hu : 0 < u)
    (addr : ι → Parameter s) (inj : Function.Injective addr)
    (marg : ∀ k, marginal r v (Measure.dirac 1) (addr k) = gaussianReal 0 u)
    (c : ι → ℝ) (offset : ℝ) (safe : (∀ k, c k = 0) → offset ≠ 0) :
    ∀ᵐ ζ ∂standardLaw s r v, offset + ∑ k, c k * ζ (addr k) ≠ 0 := by
  classical
  by_cases zero : ∀ k, c k = 0
  · simpa [zero] using (Filter.Eventually.of_forall (fun _ : Weights s ↦ safe zero) :
      ∀ᵐ _ ∂standardLaw s r v, offset ≠ 0)
  push Not at zero
  obtain ⟨k, hk⟩ := zero
  have pos : 0 < ∑ k, c k ^ 2 := Finset.sum_pos' (fun _ _ ↦ sq_nonneg _)
      ⟨k, Finset.mem_univ _, sq_pos_of_ne_zero hk⟩
  have law := init_dot_law r v u addr inj marg c
  have : NullSingletonClass (gaussianReal 0 (u * (∑ k, c k ^ 2).toNNReal)) :=
    nullSingletonClass_gaussianReal (mul_pos hu (Real.toNNReal_pos.mpr pos)).ne'
  have h := (law.ae_iff (p := fun x ↦ x ≠ -offset) (by fun_prop)).mpr (Measure.ae_ne _ _)
  filter_upwards [h] with ζ nz
  exact fun eq ↦ nz (by linarith)

/-- The index set of the vector that a branch's outgoing matrix acts on: the `N` channels of
the head mixture for an attention branch, the `4N` hidden units for an MLP branch. -/
abbrev Inputs (g : ResidualGroup s) := match g with
  | .attention _ => Channel s | .mlp _ => Hidden s

instance (g : ResidualGroup s) : Fintype (Inputs g) :=
    by cases g <;> exact inferInstanceAs (Fintype _)
instance (g : ResidualGroup s) : Nonempty (Inputs g) :=
    by cases g <;> exact inferInstanceAs (Nonempty _)

/-- The addresses of row `i` of a branch's outgoing matrix: the attention output projection
`.attn l .out i`, or the MLP down projection `.down l i`. -/
def outputRow (g : ResidualGroup s) (i : Channel s) : Inputs g → Parameter s :=
  match g with | .attention l => Parameter.attn l .out i | .mlp l => Parameter.down l i

theorem row_injective (g : ResidualGroup s) (i : Channel s) :
    Function.Injective (outputRow g i) := by
  cases g <;> intro a b eq <;> simpa [outputRow] using eq

/-- The vector that a branch's outgoing matrix multiplies at position `t`: the multi-head
attention mixture of values, or the squared-ReLU activations of the MLP. Row `outputRow g i`
applied to it, plus the output bias, is the raw branch at channel `i` (`branch_row`). -/
def projectInput (r : Recipe) (g : ResidualGroup s) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (x : Stream s T) (t : Fin T) : Inputs g → ℝ :=
  match g with
  | .attention l =>
    let n := fun k ↦ normalize r θ (.attention l) (x k)
    headValue sl t (project θ l .query (n t)) (fun k ↦ project θ l .key (n k))
        (fun k ↦ project θ l .value (n k))
  | .mlp l => fun j ↦ relu (affine (fun k i ↦ θ (.up l k i)) (fun k ↦ θ (.upBias l k))
      (normalize r θ (.mlp l) (x t)) j) ^ 2

/-- Each branch ends in an affine projection. Its inputs retain all causal
attention weights or squared-ReLU activations at the chosen position. -/
theorem branch_row (r : Recipe) (g : ResidualGroup s) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (x : Stream s T) (t : Fin T) (i : Channel s) :
    residualBranch r g θ sl x t i = x t i + (1 / depthRatio r s) *
      (θ (outputBias g i) + ∑ k, θ (outputRow g i k) * projectInput r g θ sl x t k) := by
  cases g <;> rfl

theorem stream_congr (r : Recipe) (θ ζ : Weights s) (sl : Fin s.heads → ℝ)
    (tokens : Fin T → Token s)
    (gs : List (ResidualGroup s)) (emb : ∀ t i, θ (.embed (tokens t) i) = ζ (.embed (tokens t) i))
    (owned : ∀ g ∈ gs, ∀ p, owner p = some g → θ p = ζ p) :
    streamAt r θ sl tokens gs = streamAt r ζ sl tokens gs := by
  induction gs using List.reverseRecOn with
  | nil => exact funext fun t ↦ funext (emb t)
  | append_singleton gs g ih =>
    have prev := ih (fun g hg ↦ owned g (List.mem_append_left _ hg))
    simp only [streamAt, List.foldl_append, List.foldl_cons, List.foldl_nil] at prev ⊢
    rw [prev]
    unfold residualBranch
    rw [raw_congr r g θ ζ (owned g (by simp)) sl]

/-- Changing any coordinates in the specified set leaves the observable fixed. -/
def Ignores {α : Type*} (A : Set (Parameter s)) (f : Weights s → α) : Prop :=
  ∀ θ ζ, (∀ q ∉ A, θ q = ζ q) → f θ = f ζ

theorem Ignores.gradient {A : Set (Parameter s)} {f : Weights s → ℝ} (hf : Ignores A f)
    {p : Parameter s} (hp : p ∉ A) : Ignores A (fun θ ↦ Transformer.gradient f θ p) := by
  intro θ ζ agree
  dsimp only [Transformer.gradient]
  rw [agree p hp]
  congr 1
  funext z
  apply hf
  intro q hq
  by_cases eq : q = p <;> simp [Function.update, eq, agree q hq]

theorem random_affine_ne {ι : Type*} [Fintype ι] [Nonempty ι] (r : Recipe) (v u : ℝ≥0) (hu : 0 < u)
    (addr : ι → Parameter s) (inj : Function.Injective addr)
    (marg : ∀ k, marginal r v (Measure.dirac 1) (addr k) = gaussianReal 0 u)
    {f b : Weights s → ℝ} {c : Weights s → ι → ℝ} (mf : Measurable f)
    (offset : Ignores (Set.range addr) b) (coeff : ∀ k, Ignores (Set.range addr) (fun θ ↦ c θ k))
    (eq : ∀ θ, f θ = b θ + ∑ k, c θ k * θ (addr k))
    (safe : ∀ᵐ θ ∂standardLaw s r v, (∀ k, c θ k = 0) → b θ ≠ 0) :
    ∀ᵐ θ ∂standardLaw s r v, f θ ≠ 0 := by
  classical
  let pick := fun p ↦ decide (p ∈ Set.range addr)
  apply refresh_ae r v pick (measurableSet_eq_fun mf measurable_const).compl
  filter_upwards [safe] with θ hz
  filter_upwards [fresh_row_ne r v u hu addr inj marg (c θ) (b θ) hz] with ζ nonzero
  have same (p) (hp : p ∉ Set.range addr) : refresh pick θ ζ p = θ p :=
      by simp only [refresh, pick, decide_eq_true_eq, ite_eq_right hp]
  have selected (k) : refresh pick θ ζ (addr k) = ζ (addr k) := by simp [refresh, pick]
  simpa only [eq, offset _ _ same, fun k ↦ coeff k _ _ same, selected] using nonzero

/-- Two fresh output rows cannot erase the skip contrast. If the full input
to both rows is zero, only the skip term matters. -/
theorem fresh_output_contrast (r : Recipe) (v : ℝ≥0) (hv : 0 < v) (g : ResidualGroup s)
    {i j : Channel s} (ne : i ≠ j) (skip : Weights s → ℝ) (y : Weights s → Inputs g → ℝ)
    (ms : Measurable skip) (my : ∀ k, Measurable (fun θ ↦ y θ k))
    (hs : Ignores (Set.range (outputRow g i)) skip)
    (hy : ∀ k, Ignores (Set.range (outputRow g i)) (fun θ ↦ y θ k))
    (safe : ∀ᵐ θ ∂standardLaw s r v, (∀ k, y θ k = 0) → skip θ ≠ 0) :
    ∀ᵐ θ ∂standardLaw s r v,
      skip θ + ∑ k, (θ (outputRow g i k) - θ (outputRow g j k)) * y θ k ≠ 0 := by
  let b := fun θ ↦ skip θ - ∑ k, θ (outputRow g j k) * y θ k
  have other (k : Inputs g) : outputRow g j k ∉ Set.range (outputRow g i) := by
    cases g <;> simp [outputRow, Set.mem_range, ne]
  apply random_affine_ne r v (hiddenVariance r s v)
      (hiddenVariance_pos r s hv)
    (outputRow g i) (row_injective ..) (by cases g <;> exact fun _ ↦ rfl) (b := b) (c := y)
  · fun_prop
  · intro w z same; simp only [b, hs w z same, fun k ↦ same _ (other k), fun k ↦ hy k w z same]
  · exact hy
  · intro θ; simp only [b, sub_mul, Finset.sum_sub_distrib, mul_comm (y θ _)]; ring
  · filter_upwards [safe] with θ h; intro zero; simpa [b, zero] using h zero

theorem stream_ignores (r : Recipe) (sl : Fin s.heads → ℝ) (tokens : Fin T → Token s)
    (gs : List (ResidualGroup s))
    (A : Set (Parameter s)) (emb : ∀ t i, Parameter.embed (tokens t) i ∉ A)
    (disjoint : ∀ q ∈ A, ∀ g ∈ gs, owner q ≠ some g) :
    Ignores A (fun θ ↦ streamAt r θ sl tokens gs) := by
  intro θ ζ agree
  exact stream_congr r θ ζ sl tokens gs (fun t i ↦ agree _ (emb t i))
    (fun g hg q hq ↦ agree _ (fun mem ↦ disjoint q mem g hg hq))

theorem contDiff_inner (r : Recipe) (g : ResidualGroup s) (sl : Fin s.heads → ℝ)
    {x : Weights s → Stream s T} (hx : ∀ t i, ContDiff ℝ 1 (fun θ ↦ x θ t i)) (t : Fin T)
        (k : Inputs g) :
    ContDiff ℝ 1 (fun θ ↦ projectInput r g θ sl (x θ) t k) := by
  have n site b i := contDiff_normalize (θ := id) r (fun p ↦ contDiff_apply _ _ p) site (hx b) i
  cases g with
  | attention l =>
    exact contDiff_headValue (θ := id) (fun p ↦ contDiff_apply _ _ p) l sl (n (.attention l)) t k
  | mlp l =>
    apply reluSq_contDiff.comp
    dsimp only [affine]
    fun_prop

theorem coordinate_deriv {f : Weights s → ℝ} (hf : ContDiff ℝ 1 f) (θ : Weights s)
    (p : Parameter s) :
    HasDerivAt (fun z ↦ f (Function.update θ p z)) (gradient f θ p) (θ p) :=
  (((hf.differentiable (by decide)).differentiableAt).comp (θ p)
    (hasDerivAt_update θ p (θ p)).differentiableAt).hasDerivAt

private theorem bias_not_row (g b : ResidualGroup s) (i j : Channel s) :
    outputBias b i ∉ Set.range (outputRow g j) := by
  cases b <;> cases g <;> simp [outputRow, outputBias, Set.mem_range]

theorem owner_row (g : ResidualGroup s) (i : Channel s) (k : Inputs g) :
    owner (outputRow g i k) = some g := by cases g <;> rfl

private theorem owner_bias (g : ResidualGroup s) (i : Channel s) :
    owner (outputBias g i) = some g := by cases g <;> rfl

theorem inner_ignores (r : Recipe) (g : ResidualGroup s) (A : Set (Parameter s))
    (only : ∀ p ∈ A, (∃ i : Channel s, p = outputBias g i) ∨
      ∃ (i : Channel s) (k : Inputs g), p = outputRow g i k)
    (sl : Fin s.heads → ℝ) {x : Weights s → Stream s T} (hx : Ignores A x) (t : Fin T)
        (k : Inputs g) :
    Ignores A (fun θ ↦ projectInput r g θ sl (x θ) t k) := by
  intro θ ζ same
  dsimp only
  rw [hx θ ζ same]
  cases g with
  | mlp l =>
    have agree (q : Parameter s) (h : (∀ i, q ≠ .downBias l i) ∧ ∀ i j, q ≠ .down l i j) :
        θ q = ζ q := same q fun hit ↦ by simpa [outputBias, outputRow, h.1, h.2] using only q hit
    simp only [projectInput, affine, normalize, fun a j ↦ agree (.up l a j) (by simp),
      fun a ↦ agree (.upBias l a) (by simp), fun i ↦ agree (.gain (.mlp l) i) (by simp),
      fun i ↦ agree (.shift (.mlp l) i) (by simp)]
  | attention l =>
    have agree (q : Parameter s) (h : (∀ i, q ≠ .attnBias l .out i) ∧ ∀ i j, q ≠ .attn l .out i j) :
        θ q = ζ q := same q fun hit ↦ by simpa [outputBias, outputRow, h.1, h.2] using only q hit
    have norm (z) : normalize r θ (.attention l) z = normalize r ζ (.attention l) z := by
      funext i
      simp only [normalize,
          agree (.gain (.attention l) i) (by simp), agree (.shift (.attention l) i) (by simp)]
    simp only [projectInput, project, norm, fun a j ↦ agree (.attn l .query a j) (by simp),
      fun a ↦ agree (.attnBias l .query a)
          (by simp), fun a j ↦ agree (.attn l .key a j) (by simp),
      fun a ↦ agree (.attnBias l .key a)
          (by simp), fun a j ↦ agree (.attn l .value a j) (by simp),
      fun a ↦ agree (.attnBias l .value a) (by simp)]

/-- Differentiate one residual projection with respect to an output bias at
any layer. The output matrices themselves are fixed along this coordinate. -/
theorem branch_coordinate_deriv (r : Recipe) (g : ResidualGroup s) (sl : Fin s.heads → ℝ)
    (tokens : Fin T → Token s) (gs : List (ResidualGroup s)) (t : Fin T) (θ : Weights s)
        (p : Parameter s) (j : Channel s)
    (hrow : ∀ k, outputRow g j k ≠ p) :
    let x := fun w ↦ streamAt r w sl tokens gs
    let y := fun w ↦ projectInput r g w sl (x w) t
    gradient (fun w ↦ streamAt r w sl tokens (gs ++ [g]) t j) θ p =
      gradient (fun w ↦ x w t j) θ p + (1 / depthRatio r s) *
          ((if outputBias g j = p then 1 else 0) +
        ∑ k, θ (outputRow g j k) * gradient (fun w ↦ y w k) θ p) := by
  classical
  let x := fun w ↦ streamAt r w sl tokens gs
  let y := fun w ↦ projectInput r g w sl (x w) t
  let z := Function.update θ p
  have bias : HasDerivAt (fun a ↦ z a (outputBias g j)) (if outputBias g j = p then 1 else 0)
      (θ p) := by
    by_cases eq : outputBias g j = p
    · simpa [z, eq] using! hasDerivAt_id (θ p)
    · simpa [z, Function.update_of_ne eq, eq] using hasDerivAt_const (θ p) (θ (outputBias g j))
  have dx := coordinate_deriv (streamAt_contDiff r sl tokens gs t j) θ p
  have dy (k) := coordinate_deriv (contDiff_inner r g sl (streamAt_contDiff r sl tokens gs) t k) θ p
  have sum := HasDerivAt.fun_sum (u := Finset.univ) fun k _ ↦
      (dy k).const_mul (θ (outputRow g j k))
  have h := dx.add ((bias.add sum).const_mul (1 / depthRatio r s))
  unfold gradient
  change deriv (fun a ↦ streamAt r (z a) sl tokens (gs ++ [g]) t j) (θ p) = _
  simp only [streamAt, List.foldl_append, List.foldl_cons, List.foldl_nil, branch_row]
  simpa only [z, Function.update_of_ne (hrow _)] using! h.deriv

theorem stream_fresh (r : Recipe) (sl : Fin s.heads → ℝ) (tokens : Fin T → Token s)
    (gs : List (ResidualGroup s))
    {g : ResidualGroup s} (fresh : g ∉ gs) (A : Set (Parameter s))
        (own : ∀ q ∈ A, owner q = some g) :
    Ignores A (fun θ ↦ streamAt r θ sl tokens gs) := by
  have hs := stream_ignores r sl tokens gs A (fun t i mem ↦
      by have := own (.embed (tokens t) i) mem; contradiction)
    (fun q mem b hb eq ↦ fresh ((Option.some.inj ((own q mem).symm.trans eq)).symm ▸ hb))
  exact hs

private theorem independent_coordinate {f : Weights s → ℝ} {p : Parameter s}
    (hf : Ignores {p} f) (θ : Weights s) : gradient f θ p = 0 := by
  have eq (a : ℝ) : f (Function.update θ p a) = f θ :=
      hf _ _ (fun q h ↦ Function.update_of_ne h ..)
  simp [gradient, eq]

/-- At its own branch an output-bias coordinate enters the residual stream
as an exact scaled basis vector, even for a general causal sequence. -/
theorem injection_gradient (r : Recipe) (sl : Fin s.heads → ℝ) (tokens : Fin T → Token s)
    (gs : List (ResidualGroup s)) (g : ResidualGroup s) (fresh : g ∉ gs)
    (θ : Weights s) (t : Fin T) (i j : Channel s) :
    gradient (fun w ↦ streamAt r w sl tokens (gs ++ [g]) t j) θ (outputBias g i) =
      (1 / depthRatio r s) * (Pi.single i 1 : Channel s → ℝ) j := by
  let p := outputBias g i
  let x := fun w ↦ streamAt r w sl tokens gs
  have past : Ignores {p} x :=
      stream_fresh r sl tokens gs fresh _ (by rintro z rfl; exact owner_bias ..)
  have silent : gradient (fun w ↦ x w t j) θ p = 0 :=
    independent_coordinate (fun w z same ↦ congrFun (congrFun (past w z same) t) j) θ
  have inner (k) : gradient (fun w ↦ projectInput r g w sl (x w) t k) θ p = 0 :=
    independent_coordinate
      (inner_ignores r g _ (by rintro _ rfl; exact Or.inl ⟨i, rfl⟩) sl past t k) θ
  have eq (k) : outputBias g k = outputBias g i ↔ k = i := by cases g <;> simp [outputBias]
  have h := branch_coordinate_deriv r g sl tokens gs t θ p j (fun k eq ↦
      bias_not_row g g i j ⟨k, eq⟩)
  change _ = gradient (fun w ↦ x w t j) θ p + _ *
      ((if outputBias g j = outputBias g i then 1 else 0) +
      ∑ k, θ (outputRow g j k) * gradient (fun w ↦ projectInput r g w sl (x w) t k) θ p) at h
  simpa [silent, inner, eq, Pi.single_apply] using h

/-- A parameter outside both output rows and biases has a nonzero residual
gradient contrast after this branch whenever the previous contrast survives
or the branch has a nonzero input derivative. -/
theorem gaussian_coordinate_step (r : Recipe) (v : ℝ≥0) (hv : 0 < v) (sl : Fin s.heads → ℝ)
    (tokens : Fin T → Token s) (gs : List (ResidualGroup s)) (g : ResidualGroup s) (fresh : g ∉ gs)
    (t : Fin T) {i j : Channel s} (ne : i ≠ j) (p : Parameter s)
    (rows : ∀ b k, outputRow g b k ≠ p) (bias : ∀ b, outputBias g b ≠ p)
    (safe : ∀ᵐ θ ∂standardLaw s r v, (∀ k, gradient (fun w ↦ projectInput r g w sl
      (streamAt r w sl tokens gs) t k) θ p = 0) →
        gradient (fun w ↦ streamAt r w sl tokens gs t i) θ p -
        gradient (fun w ↦ streamAt r w sl tokens gs t j) θ p ≠ 0) :
    ∀ᵐ θ ∂standardLaw s r v,
      gradient (fun w ↦ streamAt r w sl tokens (gs ++ [g]) t i) θ p -
      gradient (fun w ↦ streamAt r w sl tokens (gs ++ [g]) t j) θ p ≠ 0 := by
  let x := fun w ↦ streamAt r w sl tokens gs
  let y := fun w ↦ projectInput r g w sl (x w) t
  let dx := fun θ b ↦ gradient (fun w ↦ x w t b) θ p
  let dy := fun θ k ↦ gradient (fun w ↦ y w k) θ p
  let q := 1 / depthRatio r s
  let A := Set.range (outputRow g i)
  have outside : p ∉ A := by rintro ⟨k, eq⟩; exact rows i k eq
  have past : Ignores A x :=
      stream_fresh r sl tokens gs fresh A (by rintro _ ⟨k, rfl⟩; exact owner_row ..)
  have fixed (k) : Ignores A (fun θ ↦ dy θ k) := (inner_ignores r g A (by
    rintro _ ⟨a, rfl⟩; exact Or.inr ⟨i, a, rfl⟩) sl past t k).gradient outside
  have old (b) : Ignores A (fun θ ↦ dx θ b) := Ignores.gradient (fun w z same ↦
      congrFun (congrFun (past w z same) t) b) outside
  have mx (b) := (gradient_continuous (streamAt_contDiff r sl tokens gs t b) p).measurable
  have my (k) := (gradient_continuous
    (contDiff_inner r g sl (streamAt_contDiff r sl tokens gs) t k) p).measurable
  have qp : q ≠ 0 := one_div_ne_zero (depthRatio_pos r s).ne'
  have signal := fresh_output_contrast r v hv g ne (fun θ ↦ dx θ i - dx θ j)
      (fun θ k ↦ q * dy θ k)
    ((mx i).sub (mx j)) (fun k ↦ (my k).const_mul q)
    (fun w z same ↦ congrArg₂ (· - ·) (old i w z same) (old j w z same))
    (fun k w z same ↦ congrArg (q * ·) (fixed k w z same))
    (by
      filter_upwards [safe] with θ h
      exact fun zero ↦ h (fun k ↦ (mul_eq_zero.mp (zero k)).resolve_left qp))
  filter_upwards [signal] with θ nonzero
  apply ne_of_eq_of_ne ?_ nonzero
  rw [branch_coordinate_deriv r g sl tokens gs t θ p i (rows i),
      branch_coordinate_deriv r g sl tokens gs t θ p j (rows j)]
  have term (k) : (θ (outputRow g i k) - θ (outputRow g j k)) * (q * dy θ k) =
      q * (θ (outputRow g i k) * dy θ k) - q * (θ (outputRow g j k) * dy θ k) := by ring
  simp only [ite_eq_right (bias _), zero_add, term, Finset.sum_sub_distrib, ← Finset.mul_sum, dx,
      dy, q, x, y]; ring

/-- The response of two stream coordinates to perturbing a single earlier
output bias. A contrast survives every subsequent fresh residual block. -/
def contrast (r : Recipe) (sl : Fin s.heads → ℝ) (tokens : Fin T → Token s)
    (gs : List (ResidualGroup s))
    (b : ResidualGroup s) (t : Fin T) (i j : Channel s) (θ : Weights s) :=
  let x := fun w ↦ streamAt r w sl tokens gs
  gradient (fun w ↦ x w t i) θ (outputBias b i) - gradient (fun w ↦ x w t j) θ (outputBias b i)

theorem gaussian_prefix_contrast (r : Recipe) (v : ℝ≥0) (hv : 0 < v) (sl : Fin s.heads → ℝ)
    (tokens : Fin T → Token s)
    (gs : List (ResidualGroup s)) (nd : gs.Nodup) (b : ResidualGroup s) (mem : b ∈ gs) (t : Fin T)
    {i j : Channel s} (ne : i ≠ j) : ∀ᵐ θ ∂standardLaw s r v, contrast r sl tokens gs b t i j θ ≠
        0 := by
  classical
  induction gs using List.reverseRecOn with
  | nil => simp at mem
  | append_singleton gs g ih =>
    obtain ⟨nd', fresh⟩ : gs.Nodup ∧ g ∉ gs :=
      ⟨(List.nodup_append'.mp nd).1, fun h ↦ (List.nodup_append'.mp nd).2.2 h (by simp)⟩
    by_cases last : b = g
    · subst b
      apply Filter.Eventually.of_forall; intro θ
      simp [contrast, injection_gradient r sl tokens gs g fresh, ne.symm, depthRatio]
    · have prev := ih nd' (by simpa [last] using mem)
      apply gaussian_coordinate_step r v hv sl tokens gs g fresh t ne (outputBias b i)
        (fun j k eq ↦ bias_not_row g b i j ⟨k, eq⟩)
        (fun k eq ↦ last ((owner_bias b i).symm.trans
          ((congrArg owner eq).symm.trans (owner_bias g k)) |> Option.some.inj))
      filter_upwards [prev] with θ sig; exact fun _ ↦ sig

end JaxHPLean.Transformer.BranchSignal
