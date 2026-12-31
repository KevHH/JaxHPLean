/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Signal.TangentStack

/-! Apply the Jacobian estimate to an actual parameter of the initialized
transformer. The incoming residual vector is the real random prefix. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory Filter
open scoped NNReal Topology
variable {s : Shape}

/-- The stream derivative contributed directly by one output-bias coordinate. -/
def seed (r : Recipe) (i : Channel s) (j : Channel s) :=
  (1 / depthRatio r s) * (Pi.single i 1 : Channel s → ℝ) j

private theorem stream_append (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ) (u : Token s)
    (before after : List (ResidualGroup s)) :
    streamAt r θ sl (fun _ : Fin 1 ↦ u) (before ++ after) 0 =
      blockMap r θ sl after (streamAt r θ sl (fun _ : Fin 1 ↦ u) before 0) := by
  induction after using List.reverseRecOn with
  | nil => simp [blockMap]
  | append_singleton gs g ih =>
    have e (z : Stream s 1) : (fun _ : Fin 1 ↦ z 0) = z := funext fun k ↦
        congrArg z (Subsingleton.elim 0 k)
    rw [← List.append_assoc]
    simp only [streamAt, blockMap, List.foldl_append, List.foldl_cons, List.foldl_nil] at ih ⊢
    rw [← ih, e]

private theorem blockMap_congr (r : Recipe) (θ ζ : Weights s) (sl : Fin s.heads → ℝ)
    (gs : List (ResidualGroup s)) (same : ∀ g ∈ gs, ∀ p, owner p = some g → θ p = ζ p)
        (x : Channel s → ℝ) :
    blockMap r θ sl gs x = blockMap r ζ sl gs x := by
  induction gs generalizing x with
  | nil => rfl
  | cons g gs ih =>
    simp only [blockMap, List.foldl_cons] at ih ⊢
    rw [ih (fun h hh ↦ same h (List.mem_cons_of_mem _ hh))]
    have eq := raw_congr r g θ ζ (same g (by simp)) sl (fun _ : Fin 1 ↦ x)
    congr 1
    funext j
    change _ + _ * rawBranch r g θ sl _ 0 j = _ + _ * rawBranch r g ζ sl _ 0 j
    rw [eq]

/-- The gradient of the terminal residual vector with respect to a selected
raw output bias is precisely its injected basis vector transported through
all later attention and MLP branches. -/
theorem interior_gradient (r : Recipe) (θ : Weights s) (fixed : initialized θ = θ)
    (sl : Fin s.heads → ℝ) (u : Token s) (before after : List (ResidualGroup s))
    (g : ResidualGroup s) (early : g ∉ before) (late : g ∉ after) (i j : Channel s) :
    let start := before ++ [g]
    let cut := streamAt r θ sl (fun _ : Fin 1 ↦ u) start 0
    gradient (fun w ↦
        streamAt r w sl (fun _ : Fin 1 ↦ u) (start ++ after) 0 j) θ (outputBias g i) =
      (transport r θ sl cut (seed r i) after).2 j := by
  let p := outputBias g i
  let start := before ++ [g]
  let x := fun a ↦ streamAt r (Function.update θ p a) sl (fun _ : Fin 1 ↦ u) start 0
  have dx : HasDerivAt x (seed r i) (θ p) := by
    apply hasDerivAt_pi.mpr; intro k
    simpa only [injection_gradient r sl _ before g early] using!
      (coordinate_deriv (streamAt_contDiff r sl (fun _ : Fin 1 ↦ u)
          (before ++ [g]) 0 k) θ (outputBias g i))
  have path (a) : streamAt r (Function.update θ p a) sl (fun _ : Fin 1 ↦ u) (start ++ after) 0 =
      blockMap r (initialized θ) sl after (x a) := by
    rw [stream_append, fixed]
    apply blockMap_congr
    intro h hh k owned
    apply Function.update_of_ne
    rintro rfl
    have own : owner (outputBias g i) = some g := by cases g <;> rfl
    exact late ((Option.some.inj (own.symm.trans owned)).symm ▸ hh)
  have d := (hasDerivAt_pi.mp (transport_deriv r θ sl after dx) j).deriv
  change deriv (fun a ↦
      streamAt r (Function.update θ p a) sl (fun _ : Fin 1 ↦ u) (start ++ after) 0 j) (θ p) = _
  simp_rw [path]
  simpa only [x, Function.update_eq_self] using d

/-- The state entering the suffix is sampled in the same transformer. Its bias
Jacobian column has mean squared relative drift O(1/depth), at arbitrary
width and for an interior group chosen at any layer. -/
theorem interior_bias_drift (r : Recipe) (v : ℝ≥0) (sl : Fin s.heads → ℝ) (u : Token s)
    (before after : List (ResidualGroup s)) (g : ResidualGroup s)
    (nd : ((before ++ [g]) ++ after).Nodup) (len : after.length ≤ 2 * (s.layers : ℕ))
        (i : Channel s) :
    let groups := (before ++ [g]) ++ after
    let J := fun (θ : Weights s) j ↦ gradient (fun w ↦
        streamAt r w sl (fun _ : Fin 1 ↦ u) groups 0 j) θ (outputBias g i)
    MeanBounds (standardLaw s r v) (fun θ ↦ meanSquare (fun j ↦ J θ j - seed r i j)) 0
      ((Real.exp (2 * r.baseDepth ^ 2 * maxCost r v / (s.layers : ℝ)) - 1) *
          meanSquare (seed r i)) := by
  let start := before ++ [g]
  let cut := fun θ ↦ streamAt r θ sl (fun _ : Fin 1 ↦ u) start 0
  obtain ⟨past, suffix, dis⟩ := List.nodup_append'.mp nd
  have early : g ∉ before := fun h ↦ (List.nodup_append'.mp past).2.2 h (by simp)
  have late : g ∉ after := dis (by simp)
  have meas : Measurable cut :=
      (measurable_pi_apply 0).comp (streamAt_measurable r sl (fun _ : Fin 1 ↦ u) start)
  have outside (h) (hh : h ∈ after) : Ignores {p | owner p = some h} cut := by
    have mem : h ∉ start := fun hit ↦ dis hit hh
    have frozen := stream_ignores r sl (fun _ : Fin 1 ↦ u) start {p | owner p = some h}
      (by simp [owner]) (fun p hp k hk hq ↦ mem ((Option.some.inj (hp.symm.trans hq)).symm ▸ hk))
    exact fun θ ζ same ↦ congrFun (frozen θ ζ same) 0
  have est := jacobian_drift r v sl meas (seed r i) after suffix outside len
  have eq : (fun θ ↦ meanSquare (fun j ↦ gradient (fun w ↦ streamAt r w sl (fun _ : Fin 1 ↦ u)
        (start ++ after) 0 j) θ (outputBias g i) - seed r i j)) =ᵐ[standardLaw s r v]
      (fun θ ↦ meanSquare (fun j ↦ (transport r θ sl (cut θ) (seed r i) after).2 j -
          seed r i j)) := by
    filter_upwards [initialized_ae s r v] with θ fixed
    simp only [cut, start, interior_gradient r θ fixed sl u before after g early late i]
  exact ⟨est.integrable.congr eq.symm, (integral_congr_ae eq).symm ▸ est.lower,
      (integral_congr_ae eq).symm ▸ est.upper⟩


/-- Derivative of the actual terminal stream on one token. -/
def column (r : Recipe) (sl : Fin s.heads → ℝ) (u : Token s) (g : ResidualGroup s)
    (i : Channel s) (θ : Weights s) (j : Channel s) :=
  gradient (fun w ↦
      streamAt r w sl (fun _ : Fin 1 ↦ u) (layerGroups (List.finRange _)) 0 j) θ (outputBias g i)

/-- An arbitrary branch of the model satisfies the estimate without requiring
the caller to supply a cut or any independence hypotheses. -/
theorem column_drift (r : Recipe) (v : ℝ≥0) (sl : Fin s.heads → ℝ) (u : Token s)
    (g : ResidualGroup s) (i : Channel s) :
    MeanBounds (standardLaw s r v) (fun θ ↦ meanSquare (fun j ↦ column r sl u g i θ j -
        seed r i j)) 0
      ((Real.exp (2 * r.baseDepth ^ 2 * maxCost r v / (s.layers : ℝ)) - 1) *
          meanSquare (seed r i)) := by
  let ls := List.finRange (s.layers : ℕ)
  have mem : g ∈ layerGroups ls :=
      by cases g <;> simp [ls, layerGroups, List.mem_flatMap, List.mem_finRange]
  obtain ⟨before, after, cut⟩ := List.append_of_mem mem
  have eq : layerGroups ls = (before ++ [g]) ++ after := by simpa using cut
  have len (ks : List (Layer s)) : (layerGroups ks).length = 2 * ks.length := by
    induction ks with
    | nil => rfl
    | cons k rest ih => simp [layerGroups, List.flatMap_cons] at ih ⊢; omega
  have fullLen := len ls
  rw [eq] at fullLen
  simp [ls] at fullLen
  have bd : after.length ≤ 2 * (s.layers : ℕ) := by omega
  have nd := layerGroups_nodup ls (List.nodup_finRange _)
  rw [eq] at nd
  simpa only [column, ← eq, ls] using interior_bias_drift r v sl u before after g nd bd i

end JaxHPLean.Transformer.BranchSignal
