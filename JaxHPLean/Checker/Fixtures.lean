/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Checker.Syntax

/-! The residual checker runs only these fixtures. They include two moment claims, the
reflecting and collapsing nodes of `Examples/ResidualChains.lean`, a node without a claim, and
two nodes that the checker rejects, a negative budget and a negative variance. -/

@[expose] public section

namespace JaxHPLean.Examples

/-- The reflecting node: the branch `reflect`, `x ↦ -2 x`, at scale 1 with pairing budget 0. -/
def reflected : Node := ⟨"examples/reflection", "reflect", 1, .pairingBudget 0⟩
/-- The collapsing node: the branch `collapse`, `x ↦ -x`, at scale 1 with pairing budget `-1`. -/
def collapsed : Node := ⟨"examples/collapse", "collapse", 1, .pairingBudget (-1)⟩
/-- A node at scale `1 / 4` that claims an orthogonal branch `noise` with variance 1. -/
def orthogonalClaim : Node := ⟨"examples/orthogonal", "noise", 1 / 4, .orthogonal 1⟩
/-- A node at scale `1 / 4` that claims an aligned branch with alignment 1 and variance 1. -/
def alignedClaim : Node := ⟨"examples/aligned", "custom", 1 / 4, .aligned 1 1⟩
/-- A node at scale `1 / 4` whose branch makes no claim, so the checker rejects it. -/
def unknownBranch : Node := ⟨"examples/opaque", "custom", 1 / 4, .unknown⟩
/-- A node with pairing budget `-2`, so its factor `1 + budget` is negative and the checker
rejects it. -/
def invalidBudget : Node := ⟨"examples/invalid-budget", "custom", 1, .pairingBudget (-2)⟩
/-- A node that claims an orthogonal branch with variance `-1`, which the checker rejects. -/
def invalidVariance : Node := ⟨"examples/invalid-variance", "noise", 1, .orthogonal (-1)⟩

/-- The complete, fixed inputs of the residual checker demo, with their report labels. -/
def fixtures : List (String × List Node) := [
  ("orthogonal", [orthogonalClaim]),
  ("aligned", [alignedClaim]),
  ("reflection", [reflected]),
  ("collapse", [collapsed]),
  ("opaque", [orthogonalClaim, unknownBranch, reflected]),
  ("invalid-budget", [invalidBudget]),
  ("invalid-variance", [invalidVariance])]

end JaxHPLean.Examples
