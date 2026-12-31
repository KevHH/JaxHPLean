/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Checker.Fixtures

@[expose] public section

namespace JaxHPLean.CoreTests
open Examples

/-- Compute a fixture bound directly from the quadratic mean square expansion, with no factor
when the rule or its side conditions are missing. -/
def fixtureBound (s : Node) : Option Rat := do
  let a := s.scale
  let f ← match s.rule with
    | .orthogonal v => if v < 0 then none else some (1 + a * a * v)
    | .aligned d v => if a < 0 ∨ v < 0 then none else some (1 + a * (2 * d + a * v))
    | .pairingBudget κ => some (1 + κ)
    | .unknown => none
  if f < 0 then none else some f

-- Every fixture must give the product of its conditional bounds, or be rejected.
example : fixtures.all (fun (_, nodes) ↦
    (if check nodes then some (factor nodes) else none) ==
      ((nodes.mapM fixtureBound).map List.prod)) = true := by decide +kernel

example : check [reflected] = true := by decide +kernel
example : check [collapsed] = true := by decide +kernel
example : check [orthogonalClaim, alignedClaim] = true := by decide +kernel
example : check [unknownBranch] = false := by decide +kernel
example : check [invalidBudget] = false := by decide +kernel
example : check [invalidVariance] = false := by decide +kernel
example : check [orthogonalClaim, unknownBranch, reflected] = false := by decide +kernel
example : factor [reflected, collapsed] = 0 := by decide +kernel
example : factor [orthogonalClaim] = 17/16 := by decide +kernel
example : factor [alignedClaim] = 25/16 := by decide +kernel

-- A negative residual multiplier is compatible with an orthogonal moment bound,
-- but the one-sided alignment rule requires a nonnegative multiplier.
example : check [{orthogonalClaim with scale := -1/4}] = true := by decide +kernel
example : check [{alignedClaim with scale := -1/4}] = false := by decide +kernel
example : check [{alignedClaim with rule := .aligned 1 (-1)}] = false := by decide +kernel
example : check [{reflected with rule := .pairingBudget (-100)}] = false := by decide +kernel

-- Fractions normalize exactly; no floating-point comparison is involved.
example : factor [{orthogonalClaim with scale := 2/8}] = 17/16 := by decide +kernel
example : factor [orthogonalClaim, alignedClaim] = 425/256 := by decide +kernel

theorem unknown_rejected (before after : List Node) (a : Rat) :
    check (before ++ (⟨"unknown", "branch", a, .unknown⟩ :: after)) = false := by
  simp [check, Node.Valid]

#print axioms check_iff
#print axioms unknown_rejected

end JaxHPLean.CoreTests
