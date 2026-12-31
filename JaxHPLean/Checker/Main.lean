/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Checker.Fixtures
public meta import JaxHPLean.Checker.Fixtures
public import Lean.Data.Json

/-! The checker executable `scaling-check`. For each fixture of `Fixtures.lean` it prints, as
JSON, whether `check` accepts the nodes, the mean-square factor, and the obligations that a
user must still prove for `checker_sound` to apply. It proves nothing itself. -/

@[expose] public section

open Lean JaxHPLean

/-- A rational number as the JSON string `num/den`. -/
def rational (q : Rat) : Json := Json.str s!"{q.num}/{q.den}"

/-- The name of a rule in the report. -/
def ruleName : Rule → String
  | .orthogonal _ => "orthogonal_second_moment"
  | .aligned _ _ => "alignment_and_second_moment"
  | .pairingBudget _ => "exact_pairing_budget"
  | .unknown => "unknown"

/-- The parameters in this fixture's bounds on branch mean square and alignment. -/
def parameters : Rule → Json
  | .orthogonal v => Json.mkObj [("variance", rational v)]
  | .aligned d v => Json.mkObj [("alignment", rational d), ("variance", rational v)]
  | .pairingBudget κ => Json.mkObj [("budget", rational κ)]
  | .unknown => Json.mkObj []

/-- The integrability and moment obligations on the reachable stream h and branch output b. -/
def assumptions (s : Node) : List String :=
  ["mean square(h) is integrable", "mean square(b) is integrable", "pairing(h,b) is integrable"] ++
  match s.rule with
  | .orthogonal v => ["E[pairing(h,b)] = 0", s!"E[mean square(b)] ≤ ({v}) * E[mean square(h)]"]
  | .aligned d v => [s!"E[pairing(h,b)] ≤ ({d}) * E[mean square(h)]",
      s!"E[mean square(b)] ≤ ({v}) * E[mean square(h)]"]
  | .pairingBudget κ => [s!"2 * ({s.scale}) * E[pairing(h,b)] + ({s.scale})^2 * E[mean square(b)] \
      ≤ ({κ}) * E[mean square(h)]"]
  | .unknown => ["No moment bound supplied"]

/-- One fixture node with its rule, numerical parameters and outstanding proof obligations. -/
def reportNode (s : Node) : Json := Json.mkObj [
  ("source", toJson s.source), ("branch", toJson s.branch),
  ("parameters", parameters s.rule),
  ("scale", rational s.scale), ("rule", toJson (ruleName s.rule)),
  ("status", toJson (if s.rule = .unknown then "unknown"
    else if s.Valid then "conditional" else "invalid_contract")),
  ("local_factor", if s.Valid then rational s.factor else Json.null),
  ("obligations", toJson (assumptions s))]

/-- The fixture chain, including the terminal clause of `ContractsHold`. -/
def report (label : String) (nodes : List Node) : Json := Json.mkObj [
  ("fixture", toJson label), ("accepted", toJson (check nodes)),
  ("status", toJson (if nodes.any (fun s ↦ decide (s.rule ≠ .unknown ∧ ¬s.Valid))
    then "invalid_contract" else if check nodes then "conditional" else "unknown")),
  ("factor", if check nodes then rational (factor nodes) else Json.null),
  ("terminal_obligation", "The final stream mean square is integrable"),
  ("nodes", toJson (nodes.map reportNode))]

/-- This executable renders only the fixed residual fixtures. Closed proofs live in the library,
no JSON status can discharge a Lean theorem argument. -/
def main : IO Unit := do
  let output := Json.mkObj [
    ("schema", toJson ("scaling-moment-contracts/0.1" : String)),
    ("numeric_model", toJson ("ideal_real" : String)),
    ("phase", toJson ("initialization" : String)),
    ("policy", toJson ("moment-contracts-v1; not a complete muP/CompleteP recipe" : String)),
    ("meaning", "Fixed fixtures only. For checker_sound, prove ContractsHold under one measure \
      on each reachable stream h, with b the branch output and h + scale * b the next stream. \
      The final stream mean square must also be integrable."),
    ("fixtures", toJson (Examples.fixtures.map fun (label, nodes) ↦ report label nodes))]
  (← IO.getStdout).putStrLn output.compress
