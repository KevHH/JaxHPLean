/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Signal.Incoming
public import JaxHPLean.CompleteP.Signal.BiasGradient

/-! The binary loss gradient tested along a direction selected from a single
token's prefix. All later layers and both readout rows are sampled afresh
conditional on that prefix. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory Filter
open scoped NNReal Topology
variable {h d L : ℕ+}
local notation "S" => binaryShape h d L

/-- A prefix observable may depend on the embedding and every tensor up
to and including the selected residual branch. -/
def UsesPrefix {s : Shape} {α : Type*} (u : Token s) (g : ResidualGroup s) (w : Weights s → α) :=
  ∀ θ ζ, (∀ i, θ (.embed u i) = ζ (.embed u i)) →
    (∀ b ∈ beforeGroup g ++ [g], ∀ p, owner p = some b → θ p = ζ p) → w θ = w ζ

set_option maxHeartbeats 650000 in
/-- Relative second moment of the projected loss-gradient drift. The
direction can use the selected branch's weights, including its output
matrix. The unnormalized dot product explains the factor of width. -/
theorem gradient_direction_drift (r : Recipe) (v : ℝ≥0) (sl : Fin h → ℝ) (u : Token S)
    (g : ResidualGroup S)
    (w : Weights S → Channel S → ℝ) (mw : Measurable w) (uses : UsesPrefix u g w)
    (meanSquareInt : Integrable (fun θ ↦ meanSquare (w θ)) (standardLaw S r v)) :
    let Δ := Real.exp (2 * r.baseDepth ^ 2 * maxCost r v / (L : ℝ)) - 1
    MeanBounds (standardLaw S r v)
      (fun θ ↦ (∑ i, w θ i * (scaledBiasGrad r sl u g i θ -
          scaledBiasGrad r sl u (.mlp (finalLayer S)) i θ)) ^ 2) 0
      ((4 * (v : ℝ) * r.baseWidth ^ 2 / r.normEps) * Δ *
        (Fintype.card (Channel S) * (∫ θ, meanSquare (w θ) ∂standardLaw S r v))) := by
  obtain ⟨after, groups, early, late⟩ := split_at_group g
  let start := beforeGroup g ++ [g]
  let A := {p : Parameter S | ∃ b ∈ after, owner p = some b}
  let D := depthRatio r S
  let Δ := Real.exp (2 * r.baseDepth ^ 2 * maxCost r v / (L : ℝ)) - 1
  let dir := fun θ ↦ (1 / D) • w θ
  let cut : Weights S → Channel S → ℝ := fun θ ↦ streamAt r θ sl (fun _ : Fin 1 ↦ u) start 0
  have dp : 0 < D := depthRatio_pos r S
  have nd := layerGroups_nodup (s := S) _ (List.nodup_finRange _)
  rw [groups] at nd
  obtain ⟨_, suffix, dis⟩ := List.nodup_append'.mp nd
  have length (ks : List (Layer S)) : (layerGroups ks).length = 2 * ks.length := by
    induction ks with
    | nil => rfl
    | cons b bs ih => simp [layerGroups, List.flatMap_cons] at ih ⊢; omega
  have n := length (List.finRange (L : ℕ))
  rw [groups] at n
  simp only [List.length_append, List.length_singleton, List.length_finRange] at n
  have len : after.length ≤ 2 * (L : ℕ) := by omega
  have emb (i : Channel S) : Parameter.embed u i ∉ A := by simp [A, owner]
  have past (b) (hb : b ∈ start) (p : Parameter S) (hp : owner p = some b) : p ∉ A := by
    rintro ⟨b', mem, eq⟩
    exact dis hb ((Option.some.inj (hp.symm.trans eq)).symm ▸ mem)
  have fw : Ignores A w := fun θ ζ eq ↦ uses θ ζ (fun i ↦ eq _ (emb i))
    (fun b hb p hp ↦ eq p (past b hb p hp))
  have fx : Ignores A cut := by
    intro θ ζ eq
    exact congrFun (stream_congr r θ ζ sl (fun _ : Fin 1 ↦ u) start
      (fun _ i ↦ eq _ (emb i)) (fun b hb p hp ↦ eq p (past b hb p hp))) 0
  have mx : Measurable cut :=
    (measurable_pi_apply (0 : Fin 1)).comp
      (streamAt_measurable (s := S) r sl (fun _ : Fin 1 ↦ u) start)
  have scale (θ) : meanSquare (dir θ) = (1 / D) ^ 2 * meanSquare (w θ) := by
    simp only [dir, meanSquare, average, Pi.smul_apply, smul_eq_mul, mul_pow, ← Finset.mul_sum,
        mul_div_assoc]
  have ed : Integrable (fun θ ↦ meanSquare (dir θ)) (standardLaw S r v) :=
      by simp_rw [scale]; exact meanSquareInt.const_mul _
  have mom :=
      jacobian_drift_fresh_direction r v sl cut dir mx (mw.const_smul (1 / D)) after suffix len fx
    (fun θ ζ eq ↦ congrArg ((1 / D) • ·) (fw θ ζ eq)) ed
  have se (θ) : (∑ i, w θ i • seed (s := S) r i) = dir θ := by
    ext j; simp [seed, dir, D, Pi.single_apply, Finset.sum_apply, mul_ite, mul_comm]
  have eq : (fun θ ↦ meanSquare (∑ i, w θ i • (column r sl u g i θ -
      seed r i))) =ᵐ[standardLaw S r v]
      (fun θ ↦ meanSquare ((transport r θ sl (cut θ) (dir θ) after).2 - dir θ)) := by
    filter_upwards [initialized_ae S r v] with θ fixed
    let J := fderiv ℝ (blockMap r (initialized θ) sl after) (cut θ)
    have col (i) : column r sl u g i θ = J (seed r i) := by
      rw [show J (seed r i) = (transport r θ sl (cut θ) (seed r i) after).2 from
        (transport_linear ..).symm]
      ext j
      dsimp only [column]; rw [groups]
      exact interior_gradient r θ fixed sl u (beforeGroup g) after g early late i j
    have all : (∑ i, w θ i • column r sl u g i θ) = J (dir θ) := by
      rw [← se θ, map_sum]
      simp only [map_smul, col]
    rw [show (∑ i, w θ i • (column r sl u g i θ - seed r i)) =
        (∑ i, w θ i • column r sl u g i θ) - (∑ i, w θ i •
            seed r i) by simp only [smul_sub, Finset.sum_sub_distrib],
      all, se, transport_linear]
  have inp := MeanBounds.mk (mom.integrable.congr eq.symm) ((integral_congr_ae eq).symm ▸ mom.lower)
    ((integral_congr_ae eq).symm ▸ mom.upper)
  have rows (word : Fin 2) : Ignores (Set.range (Parameter.readout (s := S) word)) w := by
    intro θ ζ agree
    apply uses θ ζ
    · intro i; exact agree _ (by simp)
    · intro b hb p hp; apply agree; rintro ⟨k, rfl⟩; cases hp
  have bound := gradient_drift_of_columns r v sl u g w mw rows inp
  have convertCap : 4 * (D * r.baseWidth) ^ 2 * (v : ℝ) * Fintype.card (Channel S) *
      (Δ * ∫ θ, meanSquare (dir θ) ∂standardLaw S r v) / r.normEps =
      (4 * (v : ℝ) * r.baseWidth ^ 2 / r.normEps) * Δ *
        (Fintype.card (Channel S) * (∫ θ, meanSquare (w θ) ∂standardLaw S r v)) := by
    simp_rw [scale]; rw [integral_const_mul]; field_simp
  rw [convertCap] at bound
  exact bound

end JaxHPLean.Transformer.BranchSignal
