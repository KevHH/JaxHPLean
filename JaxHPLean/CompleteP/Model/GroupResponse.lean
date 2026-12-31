/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Model.TransformerCalculus
public import Mathlib.Analysis.Calculus.Deriv.Prod

/-! Eq. 4 and Eq. 6 for a named, whole residual parameter group. Hold the
incoming stream fixed and take the segment between the old and new weights
of that group. Both pre-LayerNorm parameters belong to their branch. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer

/-- One of the two residual branches of a layer, as a parameter group: the attention branch or
the MLP branch of layer `l`. A group includes the LayerNorm in front of its branch (`owner`). -/
inductive ResidualGroup (s : Shape)
  | attention (l : Layer s)
  | mlp (l : Layer s)

/-- The residual group of a parameter. The attention matrices and biases of layer `l` and the
LayerNorm in front of them belong to `.attention l`; the MLP matrices and biases and their
LayerNorm belong to `.mlp l`. The embeddings, the readout and the final LayerNorm belong to no
group. -/
def owner {s : Shape} : Parameter s → Option (ResidualGroup s)
  | .attn l .. | .attnBias l .. | .gain (.attention l) _ | .shift (.attention l) _ =>
    some (.attention l)
  | .up l .. | .upBias l .. | .down l .. | .downBias l .. | .gain (.mlp l) _
  | .shift (.mlp l) _ => some (.mlp l)
  | _ => none

deriving instance DecidableEq for ResidualGroup

instance {s : Shape} : Finite (ResidualGroup s) := Finite.of_surjective (fun p : Layer s × Bool ↦
    if p.2 then ResidualGroup.attention p.1 else ResidualGroup.mlp p.1) (by
      intro g; cases g with
      | attention l => exact ⟨(l, true), rfl⟩
      | mlp l => exact ⟨(l, false), rfl⟩)

/-- The segment from `θ` towards `next` on which only group `g` moves: at `a` its parameters are
`θ p + a * (next p - θ p)`, and every other parameter stays at `θ p`. -/
def groupPath {s : Shape} (g : ResidualGroup s) (θ next : Weights s) (a : ℝ) : Weights s :=
  fun p ↦ if owner p = some g then θ p + a * (next p - θ p) else θ p

/-- The unscaled residual branch with its own normalization, using the incoming
stream appropriate to that half of the transformer layer. -/
def rawBranch {s : Shape} {T : ℕ} (r : Recipe) (g : ResidualGroup s) (θ : Weights s)
    (sl : Fin s.heads → ℝ) (x : Stream s T) : Stream s T :=
  match g with
  | .attention l => attention θ l sl (fun t ↦ normalize r θ (.attention l) (x t))
  | .mlp l => fun t ↦ mlp θ l (normalize r θ (.mlp l) (x t))

/-- One half of a transformer layer: the stream `x` plus `1 / depthRatio` times the output of
the branch `g`. A `block` is the MLP half applied after the attention half
(`fold_blocks`). -/
def residualBranch {s : Shape} {T : ℕ} (r : Recipe) (g : ResidualGroup s) (θ : Weights s)
    (sl : Fin s.heads → ℝ) (x : Stream s T) : Stream s T :=
  fun t i ↦ x t i + (1 / depthRatio r s) * rawBranch r g θ sl x t i

/-- The direct response can use the actual, initialization-dependent incoming stream. -/
theorem continuous_residualBranch {s : Shape} {T : ℕ} (r : Recipe) (g : ResidualGroup s)
    (sl : Fin s.heads → ℝ) :
    Continuous (fun z : Weights s × Stream s T ↦ residualBranch r g z.1 sl z.2) := by
  apply continuous_pi
  intro t
  apply continuous_pi
  intro i
  have w (p : Parameter s) : ContDiff ℝ 1 (fun z : Weights s × Stream s T ↦ z.1 p) := by fun_prop
  have x (t : Fin T) (i : Channel s) :
      ContDiff ℝ 1 (fun z : Weights s × Stream s T ↦ z.2 t i) := by fun_prop
  apply Continuous.add (x t i).continuous
  apply continuous_const.mul
  cases g with
  | attention l =>
    exact (contDiff_attention w l sl
      (fun k ↦ contDiff_normalize r w (.attention l) (x k)) t i).continuous
  | mlp l => exact (contDiff_mlp w l (contDiff_normalize r w (.mlp l) (x t)) i).continuous

/-- The velocity of `groupPath`: `next p - θ p` on the parameters of group `g`, and zero on every
other parameter. -/
def groupDirection {s : Shape} (g : ResidualGroup s) (θ next : Weights s) : Weights s :=
  fun p ↦ if owner p = some g then next p - θ p else 0

theorem group_deriv {s : Shape} (g : ResidualGroup s) (θ next : Weights s) {f : Weights s → ℝ}
    (hf : DifferentiableAt ℝ f θ) :
    HasDerivAt (fun a ↦ f (groupPath g θ next a)) (fderiv ℝ f θ (groupDirection g θ next)) 0 := by
  have slope : HasDerivAt (groupPath g θ next) (groupDirection g θ next) 0 := by
    apply hasDerivAt_pi.mpr
    intro p
    by_cases h : owner p = some g <;> simp only [groupPath, groupDirection, h, ite_true, ite_false]
    · simpa using (((hasDerivAt_id (0 : ℝ)).mul_const (next p - θ p)).const_add (θ p))
    · exact hasDerivAt_const _ _
  have zero : groupPath g θ next 0 = θ := by ext p; simp [groupPath]
  exact (show HasFDerivAt f (fderiv ℝ f θ) (groupPath g θ next 0) from zero.symm ▸ hf.hasFDerivAt)
    |>.comp_hasDerivAt 0 slope

/-- Along a whole-group update, the tangent to a C¹ observable is continuous in
the initial weights if the trained weights are continuous. -/
theorem group_tangent_continuous {s : Shape} (g : ResidualGroup s) {next : Weights s → Weights s}
    (hn : Continuous next) {f : Weights s → ℝ} (hf : ContDiff ℝ 1 f) :
    Continuous (fun θ ↦ deriv (fun a ↦ f (groupPath g θ (next θ) a)) 0) := by
  have cd : Continuous (fun θ ↦ groupDirection g θ (next θ)) := by
    apply continuous_pi
    intro p
    by_cases h : owner p = some g <;> simp only [groupDirection, h, ite_true, ite_false]
    · exact ((continuous_apply p).comp hn).sub (continuous_apply p)
    · exact continuous_const
  simp_rw [fun θ ↦ (group_deriv g θ (next θ) (hf.differentiable (by decide) θ)).deriv]
  exact (hf.continuous_fderiv_apply (by decide)).comp (continuous_id.prodMk cd)

/-- The net change `f 1 - f 0` of a path of vectors `f`, coordinate by coordinate. Along the
segment from the old to the new weights of a group it is the actual movement of Eq. 4. -/
def netChange {ι : Type*} (f : ℝ → ι → ℝ) (i : ι) := f 1 i - f 0 i
/-- The tangent `f' 0` of a path of vectors at its start, coordinate by coordinate: the
first-order part of the net change in Eq. 4. -/
def tangent {ι : Type*} (f : ℝ → ι → ℝ) (i : ι) := deriv (fun a ↦ f a i) 0
/-- The nonlinear remainder of Eq. 4, net change minus tangent. Its mean square over the
tangent's is the squared ratio of Euclidean norms, which means something only when the tangent
is nonzero. -/
def remainder {ι : Type*} (f : ℝ → ι → ℝ) (i : ι) := netChange f i - tangent f i
/-- Scaling a branch by `q` multiplies its mean square by `q²`. -/
theorem scale_square {ι : Type*} [Fintype ι] (q : ℝ) (x : ι → ℝ) :
    meanSquare (fun i ↦ q * x i) = q ^ 2 * meanSquare x := by
  simp only [meanSquare, average, mul_pow, ← Finset.mul_sum]
  ring

/-- Direct squared movement has the factor 1/d². The relative nonlinear
remainder is unchanged by the skip addition and the depth multiplier. Thus
a positive lower bound must come from the unscaled *trained* branch response. -/
theorem whole_group_response {s : Shape} {T : ℕ} (r : Recipe) (g : ResidualGroup s)
    (θ next : Weights s) (sl : Fin s.heads → ℝ) (x : Stream s T) (t : Fin T) :
    let branch := fun a ↦ rawBranch r g (groupPath g θ next a) sl x t
    let stream := fun a ↦ residualBranch r g (groupPath g θ next a) sl x t
    meanSquare (netChange stream) = meanSquare (netChange branch) / depthRatio r s ^ 2 ∧
    (0 < meanSquare (tangent branch) → 0 < meanSquare (tangent stream) ∧
      meanSquare (remainder stream) / meanSquare (tangent stream) =
        meanSquare (remainder branch) / meanSquare (tangent branch)) := by
  let q := 1 / depthRatio r s
  let b := fun a ↦ rawBranch r g (groupPath g θ next a) sl x t
  let f := fun a i ↦ x t i + q * b a i
  have net : netChange f = fun i ↦ q * netChange b i := by funext i; dsimp [netChange, f]; ring
  have lin : tangent f = fun i ↦ q * tangent b i := by
    funext i
    exact (deriv_const_add _).trans (deriv_const_mul_field q)
  have remn : remainder f = fun i ↦ q * remainder b i := by
    funext i
    simp only [remainder, net, lin, mul_sub]
  change meanSquare (netChange f) = _ ∧ (0 < meanSquare (tangent b) → 0 < meanSquare (tangent f) ∧
    meanSquare (remainder f) / meanSquare (tangent f) = _)
  have hq : 0 < q := one_div_pos.mpr (depthRatio_pos r s)
  rw [net, lin, remn, scale_square, scale_square, scale_square]
  constructor
  · dsimp [q, b]; ring
  · intro signal
    exact ⟨mul_pos (sq_pos_of_pos hq) signal, mul_div_mul_left _ _ (pow_ne_zero 2 hq.ne')⟩

end JaxHPLean.Transformer
