/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

/-! Executable contract syntax uses only Lean's bundled exact rational arithmetic.
The semantic interpretation and its soundness theorem are in `Soundness.lean`. -/

@[expose] public section

namespace JaxHPLean

/-- The claim that a residual node makes about its branch, from which the checker computes the
node's mean-square factor. -/
inductive Rule where
  /-- Zero expected pairing, weaker than conditional centering of the entire branch. -/
  | orthogonal (variance : Rat)
  /-- The expected pairing is bounded by `alignment` times the input mean square. The
  expected branch mean square is at most `variance` times it. -/
  | aligned (alignment variance : Rat)
  /-- The increase in expected mean square is at most `budget` times the input mean square. -/
  | pairingBudget (budget : Rat)
  /-- No claim: the checker rejects the node. -/
  | unknown
  deriving Repr, DecidableEq

/-- One residual update `h ↦ h + scale * branch h` of a straight-line program, with the rule
that it claims for its branch. -/
structure Node where
  /-- Where the node comes from, for the report. -/
  source : String
  /-- The key of the branch, which `Branches` interprets. -/
  branch : String
  /-- The factor in front of the branch output. -/
  scale : Rat
  /-- The claim about the branch. -/
  rule : Rule
  deriving Repr, DecidableEq

/-- The bound on the relative increase in expected mean square that the node's rule gives:
at scale `a`, it is `a² v` for an orthogonal branch, `2 a d + a² v` for an aligned one,
the budget itself, or 0 without a claim. -/
def Node.budget (s : Node) : Rat := match s.rule with
  | .orthogonal v => s.scale ^ 2 * v
  | .aligned d v => 2 * s.scale * d + s.scale ^ 2 * v
  | .pairingBudget κ => κ
  | .unknown => 0

/-- The factor `1 + budget` by which the node may multiply the expected mean square of the
stream. -/
def Node.factor (s : Node) : Rat := 1 + s.budget

/-- The side conditions under which the factor is a sound bound: the factor and every variance are
nonnegative, an aligned node has nonnegative scale, and a node without a claim is never valid. -/
def Node.Valid (s : Node) : Prop :=
  0 ≤ s.factor ∧ match s.rule with
  | .orthogonal v => 0 ≤ v
  | .aligned _ v => 0 ≤ s.scale ∧ 0 ≤ v
  | .pairingBudget _ => True
  | .unknown => False

instance (s : Node) : Decidable s.Valid := by
  unfold Node.Valid
  cases s.rule <;> infer_instance

/-- The checker: it accepts a program when every node is valid. `checker_sound` states what
acceptance means. -/
def check (nodes : List Node) : Bool := nodes.all fun s ↦ decide s.Valid

/-- The product of the nodes' factors: the bound on the growth of expected mean square over
the whole program. -/
def factor (nodes : List Node) : Rat := nodes.foldr (fun s acc ↦ s.factor * acc) 1

theorem check_iff (nodes : List Node) : check nodes = true ↔ ∀ s ∈ nodes, s.Valid := by
  simp [check]

end JaxHPLean
