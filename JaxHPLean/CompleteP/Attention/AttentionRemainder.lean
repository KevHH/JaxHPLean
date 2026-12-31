/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Model.GroupResponse
public import Mathlib.Data.Matrix.Mul

/-! On one token the whole attention branch, including pre-LayerNorm, has
an exact cubic expansion along a finite parameter update. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open Matrix (mulVec)
variable {s : Shape}

/-- Coefficients in ascending order. The value projection sees an affine
change in normalized input, giving linear and quadratic terms. The outgoing
projection adds one further matrix change. -/
def attentionCoeffs (r : Recipe) (θ next : Weights s) (l : Layer s) (x : Channel s → ℝ) :
    Fin 4 → Channel s → ℝ :=
  let z := normalize r θ (.attention l) x
  let dz := normalize r next (.attention l) x - z
  let W := fun p i j ↦ θ (.attn l p i j)
  let dW := fun p i j ↦ next (.attn l p i j) - W p i j
  let db := fun p i ↦ next (.attnBias l p i) - θ (.attnBias l p i)
  let v := project θ l .value z
  let v₁ := db .value + mulVec (dW .value) z + mulVec (W .value) dz
  let v₂ := mulVec (dW .value) dz
  ![project θ l .out v, db .out + mulVec (dW .out) v + mulVec (W .out) v₁,
    mulVec (W .out) v₂ + mulVec (dW .out) v₁, mulVec (dW .out) v₂]

private theorem dot_poly {ι : Type*} [Fintype ι] (w dw z z₁ z₂ : ι → ℝ) (a : ℝ) :
    (∑ j, (w j + a * dw j) * (z j + a * z₁ j + a ^ 2 * z₂ j)) = (∑ j, w j * z j) +
      a * ((∑ j, dw j * z j) + ∑ j, w j * z₁ j) +
      a ^ 2 * ((∑ j, w j * z₂ j) + ∑ j, dw j * z₁ j) + a ^ 3 * ∑ j, dw j * z₂ j := by
  simp only [mul_add, Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl; intro j _; ring

/-- Along the segment from `θ` to `next` in the attention group of layer `l`, the attention
branch at the first position is a cubic polynomial in the step fraction `a`, with coefficients
`attentionCoeffs`. At the first position softmax sees one key, so the branch is the output
projection of the value projection of the normalized input. Each projection is affine in its
weights, and the normalization is affine in its gain and shift. -/
theorem attention_path_cubic {T : ℕ} [NeZero T] (r : Recipe) (θ next : Weights s) (l : Layer s)
    (sl : Fin s.heads → ℝ)
    (x : Stream s T) (a : ℝ) (i : Channel s) :
    let c := attentionCoeffs r θ next l (x 0)
    rawBranch r (.attention l) (groupPath (.attention l) θ next a) sl x 0 i =
      c 0 i + a * c 1 i + a ^ 2 * c 2 i + a ^ 3 * c 3 i := by
  let path := groupPath (.attention l) θ next a
  let z := normalize r θ (.attention l) (x 0)
  let dz := normalize r next (.attention l) (x 0) - z
  let W := fun p i j ↦ θ (.attn l p i j)
  let dW := fun p i j ↦ next (.attn l p i j) - W p i j
  let db := fun p i ↦ next (.attnBias l p i) - θ (.attnBias l p i)
  let v := project θ l .value z
  let v₁ := db .value + mulVec (dW .value) z + mulVec (W .value) dz
  let v₂ := mulVec (dW .value) dz
  have norm (j) : normalize r path (.attention l) (x 0) j = z j + a * dz j := by
    simp only [path, z, dz, normalize, groupPath, owner, ite_true, Pi.sub_apply]; ring
  have expand (p : Projection) (y y₁ y₂ : Channel s → ℝ) (j : Channel s) :
      project path l p (fun k ↦ y k + a * y₁ k + a ^ 2 * y₂ k) j =
        project θ l p y j + a * (db p j + mulVec (dW p) y j + mulVec (W p) y₁ j) +
        a ^ 2 * (mulVec (W p) y₂ j + mulVec (dW p) y₁ j) + a ^ 3 * mulVec (dW p) y₂ j := by
    simp only [project, affine, path, groupPath, owner, ite_true]
    rw [dot_poly]
    dsimp only [mulVec, dotProduct, W, dW, db]; ring
  have value (j) : project path l .value (normalize r path (.attention l) (x 0)) j =
      v j + a * v₁ j + a ^ 2 * v₂ j := by
    have ev := expand .value z dz 0 j
    simpa only [← funext norm, Pi.zero_apply, mul_zero, add_zero, zero_add, mulVec,
      dotProduct, Finset.sum_const_zero,
      Pi.add_apply, v, v₁, v₂] using ev
  change project path l .out _ i = _
  have one (j : Channel s) : headValue sl (0 : Fin T)
      (project path l .query (normalize r path (.attention l) (x 0)))
      (fun t ↦ project path l .key (normalize r path (.attention l) (x t)))
      (fun t ↦ project path l .value (normalize r path (.attention l) (x t))) j =
      v j + a * v₁ j + a ^ 2 * v₂ j := by
    simpa only [headValue, attend_first] using value j
  rw [funext one]
  exact expand .out v v₁ v₂ i

/-- Exact local finite remainder of the whole attention group. Depth scaling
divides both the tangent and these higher-order terms by the depth ratio. -/
theorem attention_remainder {T : ℕ} [NeZero T] (r : Recipe) (θ next : Weights s) (l : Layer s)
    (sl : Fin s.heads → ℝ)
    (x : Stream s T) (i : Channel s) :
    let c := attentionCoeffs r θ next l (x 0)
    let f := fun a ↦ rawBranch r (.attention l) (groupPath (.attention l) θ next a) sl x 0
    tangent f i = c 1 i ∧ remainder f i = c 2 i + c 3 i := by
  let c := attentionCoeffs r θ next l (x 0)
  let f := fun a ↦ rawBranch r (.attention l) (groupPath (.attention l) θ next a) sl x 0
  have eq (a) : f a i = c 0 i + a * c 1 i + a ^ 2 * c 2 i + a ^ 3 * c 3 i :=
      attention_path_cubic r θ next l sl x a i
  have lin : tangent f i = c 1 i := by
    unfold tangent; simp_rw [eq]
    have der :=
        (((hasDerivAt_const (0 : ℝ) (c 0 i)).add ((hasDerivAt_id (0 : ℝ)).mul_const (c 1 i))).add
          (((hasDerivAt_id (0 : ℝ)).pow 2).mul_const (c 2 i))).add
          (((hasDerivAt_id (0 : ℝ)).pow 3).mul_const (c 3 i))
    simpa using! der.deriv
  refine ⟨lin, ?_⟩
  change (f 1 i - f 0 i) - tangent f i = _
  rw [eq, eq, lin]; simp [c]; ring

end JaxHPLean.Transformer.BranchSignal
