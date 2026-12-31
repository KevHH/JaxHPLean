/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Signal.InteriorJacobian
public import JaxHPLean.CompleteP.Model.BinaryHead

/-! Compare an interior output bias to the corresponding bias in the last
MLP, at the same Gaussian initialization and after the same final LayerNorm. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory
open scoped NNReal
variable {s : Shape}

/-- The last attention is followed by exactly one positionwise MLP. -/
theorem final_layer_groups (s : Shape) : ∃ past : List (ResidualGroup s),
    layerGroups (List.finRange (s.layers : ℕ)) =
      (past ++ [.attention (finalLayer s)]) ++ [.mlp (finalLayer s)] ∧
    .attention (finalLayer s) ∉ past ∧
        .mlp (finalLayer s) ∉ past ++ [.attention (finalLayer s)] := by
  let ls := List.finRange (s.layers : ℕ)
  have hn : ls ≠ [] := by intro eq; have len := congrArg List.length eq; simp [ls] at len
  let l := finalLayer s
  let past := layerGroups ls.dropLast
  have parts : ls.dropLast ++ [l] = ls := List.dropLast_append_getLast hn
  have groups : layerGroups ls = (past ++ [.attention l]) ++ [.mlp l] := by
    calc layerGroups ls = layerGroups (ls.dropLast ++ [l]) := congrArg layerGroups parts.symm
         _ = _ := by simp [layerGroups, past]
  have nd := layerGroups_nodup ls (List.nodup_finRange _)
  rw [groups] at nd
  have cut := List.nodup_append'.mp nd
  exact ⟨past, groups, fun h ↦ (List.nodup_append'.mp cut.1).2.2 h (by simp [l]),
    fun h ↦ cut.2.2 h (by simp [l])⟩

/-- Terminal stream derivative at a causal position with respect to a shared branch bias. -/
def positionColumn {T : ℕ} (r : Recipe) (sl : Fin s.heads → ℝ) (tok : Fin T → Token s) (t : Fin T)
    (g : ResidualGroup s) (i : Channel s) (θ : Weights s) (j : Channel s) :=
  gradient (fun w ↦ streamAt r w sl tok (layerGroups (List.finRange _)) t j) θ (outputBias g i)

theorem position_final_column {T : ℕ} (r : Recipe) (sl : Fin s.heads → ℝ) (tok : Fin T → Token s)
    (t : Fin T)
    (i : Channel s) (θ : Weights s) : positionColumn r sl tok t (.mlp (finalLayer s)) i θ =
        seed r i := by
  obtain ⟨past, groups, _, early⟩ := final_layer_groups s
  funext j
  unfold positionColumn
  rw [groups]
  exact injection_gradient r sl tok _ (.mlp (finalLayer s)) early θ t i j

/-- Derivative of the normalized features with respect to a branch output bias. -/
def featureColumn (r : Recipe) (sl : Fin s.heads → ℝ) (u : Token s) (g : ResidualGroup s)
    (i : Channel s) (θ : Weights s) (k : Channel s) :=
  gradient (fun w ↦ features r w sl (fun _ : Fin 1 ↦ u) 0 k) θ (outputBias g i)

/-- Normalized feature derivative for the same shared bias and causal position. -/
def positionFeatureColumn {T : ℕ} (r : Recipe) (sl : Fin s.heads → ℝ) (tok : Fin T → Token s)
    (t : Fin T)
    (g : ResidualGroup s) (i : Channel s) (θ : Weights s) (j : Channel s) :=
  gradient (fun w ↦ features r w sl tok t j) θ (outputBias g i)

private theorem feature_chain {T : ℕ} (r : Recipe) (sl : Fin s.heads → ℝ) (tok : Fin T → Token s)
    (t : Fin T) (g : ResidualGroup s)
    (i : Channel s) (θ : Weights s) (k : Channel s) :
    let x := streamAt r θ sl tok (layerGroups (List.finRange _)) t
    positionFeatureColumn r sl tok t g i θ k =
      fderiv ℝ (fun z ↦ normalize r θ .final z k) x (positionColumn r sl tok t g i θ) := by
  let p := outputBias g i
  let gs := layerGroups (s := s) (List.finRange _)
  let x := fun a ↦ streamAt r (Function.update θ p a) sl tok gs t
  have dx : HasDerivAt x (positionColumn r sl tok t g i θ) (θ p) := hasDerivAt_pi.mpr fun j ↦
    coordinate_deriv (streamAt_contDiff r sl _ gs t j) θ p
  have df := contDiff_normalize (θ := fun _ : Channel s → ℝ ↦ θ) r (fun _ ↦ contDiff_const) .final
    (fun j ↦ contDiff_apply _ _ j) k
  have slope :=
      ((df.differentiable (by decide) (x (θ p))).hasFDerivAt.comp_hasDerivAt (θ p) dx).deriv
  have eq (a) : features r (Function.update θ p a) sl tok t k = normalize r θ .final (x a) k := by
    rw [features_stream]; cases g <;> simp [normalize, x, p, outputBias, gs, Function.update]
  change deriv (fun a ↦ features r (Function.update θ p a) sl tok t k) (θ p) = _
  simp_rw [eq]
  simpa only [Function.comp_def, x, Function.update_eq_self, gs] using slope

/-- A branch perturbation may move every output bias at once. Final
normalization contracts its deviation from the skip direction in mean square. -/
theorem position_feature_direction_meanSquare {T : ℕ} (r : Recipe) (sl : Fin s.heads → ℝ)
    (tok : Fin T → Token s) (t : Fin T) (g : ResidualGroup s)
    (θ : Weights s) (fixed : initialized θ = θ) (weights : Channel s → ℝ) :
    meanSquare (fun k ↦ ∑ i, weights i * (positionFeatureColumn r sl tok t g i θ k -
      positionFeatureColumn r sl tok t (.mlp (finalLayer s)) i θ k)) ≤
      meanSquare (∑ i, weights i • (positionColumn r sl tok t g i θ - seed r i)) / r.normEps := by
  let x := streamAt r θ sl tok (layerGroups (List.finRange _)) t
  let dir := ∑ i, weights i • (positionColumn r sl tok t g i θ - seed r i)
  have line : HasDerivAt (fun a : ℝ ↦ fun k ↦ x k + a * dir k) dir 0 := hasDerivAt_pi.mpr fun k ↦
    by simpa using (((hasDerivAt_id (0 : ℝ)).mul_const (dir k)).const_add (x k))
  have origin : (fun k ↦ x k + 0 * dir k) = x := by simp
  have eq (k) : (∑ i, weights i * (positionFeatureColumn r sl tok t g i θ k -
      positionFeatureColumn r sl tok t (.mlp (finalLayer s)) i θ k)) =
      LayerNorm.push r.normEps x dir k := by
    let A := fderiv ℝ (fun z ↦ normalize r θ .final z k) x
    have ev : A dir = ∑ i, weights i * (positionFeatureColumn r sl tok t g i θ k -
        positionFeatureColumn r sl tok t (.mlp (finalLayer s)) i θ k) := by
      simp only [dir, map_sum, map_smul, map_sub, smul_eq_mul, feature_chain,
          position_final_column, A, x]
    rw [← ev]
    have df := contDiff_normalize (θ := fun _ : Channel s → ℝ ↦ θ) r (fun _ ↦ contDiff_const)
      .final (fun j ↦ contDiff_apply _ _ j) k
    have d := (df.differentiable (by decide) x).hasFDerivAt
    have d0 : HasFDerivAt (fun z ↦ normalize r θ .final z k) A (fun j ↦ x j + 0 * dir j) :=
        origin.symm ▸ d
    have along := d0.comp_hasDerivAt 0 line
    have known := LayerNorm.normalize_line r θ .final
      (fun j ↦ (congrFun fixed (.gain .final j)).symm)
          (fun j ↦ (congrFun fixed (.shift .final j)).symm) x dir k
    exact along.unique known
  simp_rw [eq]
  exact LayerNorm.push_meanSquare r.normEps_pos x dir

/-- For one token, the final normalization bounds the mean square of a feature direction error. -/
theorem feature_direction_meanSquare (r : Recipe) (sl : Fin s.heads → ℝ) (u : Token s)
    (g : ResidualGroup s)
    (θ : Weights s) (fixed : initialized θ = θ) (weights : Channel s → ℝ) :
    meanSquare (fun k ↦ ∑ i, weights i * (featureColumn r sl u g i θ k -
      featureColumn r sl u (.mlp (finalLayer s)) i θ k)) ≤
      meanSquare (∑ i, weights i • (column r sl u g i θ - seed r i)) / r.normEps :=
  position_feature_direction_meanSquare r sl (fun _ : Fin 1 ↦ u) 0 g θ fixed weights

end JaxHPLean.Transformer.BranchSignal
