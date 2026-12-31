/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Signal.TangentStack

/-! At a single training position, an outgoing matrix entry and the bias in
its row act on the rest of the network through the same scalar. This argument
uses the actual prefix of the transformer at arbitrary weights. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open Set
variable {s : Shape} {T : ℕ}

/-- The residual branches that run before branch `g` in the forward pass, in order: the part
of `layerGroups` in front of `g` (`split_at_group`). -/
def beforeGroup (g : ResidualGroup s) :=
  (layerGroups (List.finRange (s.layers : ℕ))).takeWhile (· != g)

theorem split_at_group (g : ResidualGroup s) :
    ∃ after, layerGroups (List.finRange (s.layers : ℕ)) = (beforeGroup g ++ [g]) ++ after ∧
      g ∉ beforeGroup g ∧ g ∉ after := by
  let ls := List.finRange (s.layers : ℕ)
  have mem : g ∈ layerGroups ls :=
      by cases g <;> simp [ls, layerGroups, List.mem_flatMap, List.mem_finRange]
  obtain ⟨pre, post, cut⟩ := List.append_of_mem mem
  have nd := layerGroups_nodup ls (List.nodup_finRange _)
  rw [cut, List.nodup_append'] at nd
  have early : g ∉ pre := fun hh ↦ nd.2.2 hh (by simp)
  have late : g ∉ post := (List.nodup_cons.mp nd.2.1).1
  have before : beforeGroup g = pre := by
    change (layerGroups ls).takeWhile _ = pre
    rw [cut, List.takeWhile_append_of_pos (by
      intro x hx
      simpa using fun eq : x = g ↦ early (eq ▸ hx))]
    simp
  exact ⟨post, by simpa [before] using cut, before ▸ early, late⟩

/-- The stream reaching the chosen attention or MLP branch on this draw. -/
def incoming (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ) (tokens : Fin T → Token s)
    (g : ResidualGroup s) := streamAt r θ sl tokens (beforeGroup g)

private theorem suffix_congr (r : Recipe) (θ ζ : Weights s) (sl : Fin s.heads → ℝ)
    (g : ResidualGroup s) (agree : ∀ p, owner p ≠ some g → θ p = ζ p)
    (gs : List (ResidualGroup s)) (fresh : g ∉ gs) (x : Stream s T) :
    gs.foldl (fun z h ↦ residualBranch r h θ sl z) x =
        gs.foldl (fun z h ↦ residualBranch r h ζ sl z) x := by
  apply List.foldl_ext; intro z b hb
  have ne : b ≠ g := fun eq ↦ fresh (eq ▸ hb)
  have raw := raw_congr r b θ ζ (fun p hp ↦ agree p (by simpa [hp] using ne)) sl z
  exact congrArg (fun (y : Stream s T) t i ↦ z t i + (1 / depthRatio r s) * y t i) raw

theorem incoming_congr (r : Recipe) (θ ζ : Weights s) (sl : Fin s.heads → ℝ)
    (tokens : Fin T → Token s) (g : ResidualGroup s) (agree : ∀ p, owner p ≠ some g → θ p = ζ p) :
    incoming r θ sl tokens g = incoming r ζ sl tokens g := by
  obtain ⟨_, _, early, _⟩ := split_at_group g
  apply stream_congr
  · intro t i; exact agree _ (by simp [owner])
  · intro b hb p hp; apply agree; rw [hp]; simpa using fun eq : b = g ↦ early (eq ▸ hb)

/-- Pairwise equality at a branch's output is preserved by every later
branch, final normalization, and readout, with any sequence length. -/
theorem logits_congr_at_group (r : Recipe) (θ ζ : Weights s) (sl : Fin s.heads → ℝ)
    (tokens : Fin T → Token s) (g : ResidualGroup s) (agree : ∀ p, owner p ≠ some g → θ p = ζ p)
    (same : residualBranch r g θ sl (incoming r θ sl tokens g) =
      residualBranch r g ζ sl (incoming r θ sl tokens g)) :
    logits r θ sl tokens = logits r ζ sl tokens := by
  obtain ⟨after, cut, _, late⟩ := split_at_group g
  have past := incoming_congr r θ ζ sl tokens g agree
  have full : streamAt r θ sl tokens (layerGroups (List.finRange _)) =
      streamAt r ζ sl tokens (layerGroups (List.finRange _)) := by
    rw [cut]; simp only [streamAt, List.foldl_append, List.foldl_cons, List.foldl_nil]
    change after.foldl _ (residualBranch r g θ sl (incoming r θ sl tokens g)) =
      after.foldl _ (residualBranch r g ζ sl (incoming r ζ sl tokens g))
    rw [same, past, suffix_congr r θ ζ sl g agree after late]
  funext t w
  have featuresEq : features r θ sl tokens t = features r ζ sl tokens t := by
    rw [features_stream, features_stream, full]
    funext i
    simp only [normalize,
        agree (.gain .final i) (by simp [owner]), agree (.shift .final i) (by simp [owner])]
  simp only [logits, featuresEq, fun i ↦ agree (.readout w i) (by simp [owner])]

theorem bias_ne_row (g : ResidualGroup s) (i j : Channel s) (k : Inputs g) :
    outputBias g j ≠ outputRow g i k := by cases g <;> simp [outputRow, outputBias]

theorem bias_eq (g : ResidualGroup s) (i j : Channel s) :
    outputBias g j = outputBias g i ↔ j = i := by cases g <;> simp [outputBias]

end JaxHPLean.Transformer.BranchSignal
