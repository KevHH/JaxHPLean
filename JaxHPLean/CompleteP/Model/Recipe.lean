/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import Mathlib.Analysis.Calculus.Deriv.Polynomial
public import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
public import Mathlib.Tactic.FunProp

/-! The corrected CompleteP column of Dey et al., arXiv:2505.01618v4, Table 1
(α = 1).
Width and depth multipliers are relative to the base model. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.CompleteP
open Filter
open scoped Topology

/-- The hyperparameters of Table 1, one constructor per row: the initialization variances and
learning rates of each parameter kind, the hidden weight decay, the two residual multipliers,
the unembedding forward multiplier, and the two AdamW epsilons. -/
inductive Quantity
  | embeddingVariance | embeddingLR | preLNVariance | preLNLR
  | hiddenVariance | hiddenLR | hiddenBiasLR | hiddenDecay
  | attentionResidual | mlpResidual | finalLNVariance | finalLNLR
  | unembeddingVariance | unembeddingLR | unembeddingForward
  | residualEpsilon | embeddingUnembeddingEpsilon
  deriving DecidableEq, Repr

/-- Multipliers on the base hyperparameter, in the paper's raw coordinates
for a pre-LN transformer with untied embeddings and one-hot token inputs. -/
def multiplier (width depth : ℝ) : Quantity → ℝ
  | .hiddenVariance | .hiddenLR | .unembeddingForward | .embeddingUnembeddingEpsilon => 1 / width
  | .attentionResidual | .mlpResidual => 1 / depth
  | .residualEpsilon => 1 / (width * depth)
  | .hiddenDecay => width
  | .embeddingVariance | .embeddingLR | .preLNVariance | .preLNLR | .hiddenBiasLR
  | .finalLNVariance | .finalLNLR | .unembeddingVariance | .unembeddingLR => 1

end JaxHPLean.CompleteP
