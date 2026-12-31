/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.IR.Setup
public import Lean.Data.Json

/-! The JSON manifest of a declared training setup, schema 2.

This is the only interface between a frontend and Lean. A frontend writes a
manifest and reads a report; it never writes Lean source. `ofManifest` reads a
manifest into the IR and `toManifest` writes the IR back, so that the report can
echo what Lean understood. This file is the only place that decides which
manifests are valid: unknown or missing fields, inexact numbers and setups
outside the language are rejected with a reason. Use `parseManifest` on the
original text so repeated keys are rejected before conversion to maps. -/

@[expose] public section

namespace JaxHPLean.Jax
open Lean JaxHPLean.FC JaxHPLean.RungeKutta

/-- The schema version of manifests and reports; `ofManifest` rejects any other. -/
def schema : Nat := 2

/-- The conventions every manifest must declare. The theorems assume them. -/
def conventions : List (String × String) :=
  [("initialization", "independent_centered_gaussian"), ("loss", "sum_half_squared_error")]

/-- The value of the optimizer's `method` field: explicit Runge–Kutta, the only supported family. -/
def methodName : String := "explicit_runge_kutta"

/-- The JSON name of an activation. -/
def activationName : Activation → String
  | .identity => "identity"
  | .relu => "relu"

/-! ## Lean to JSON -/

/-- A dimension as JSON: a fixed size as a number and the width as `"n"`. -/
def dimToJson : Dim → Json
  | .fixed d => toJson d
  | .width => "n"

/-- A layer as a JSON object with its two dimensions, its activation and its three exponents. -/
def layerToJson (l : Layer) : Json := Json.mkObj [
  ("input", dimToJson l.input), ("output", dimToJson l.output),
  ("activation", activationName l.activation), ("forward", toJson l.forward),
  ("init_std", toJson l.initStd), ("rate_exponent", toJson l.rateExponent)]

/-- Rationals are strings such as `"1/10"`, in lowest terms. -/
def ratsToJson (qs : List Rat) : Json := Json.arr (qs.map fun q ↦ Json.str (toString q)).toArray

/-- An optimizer in the manifest's exact rational representation. -/
def methodToJson (T : Tableau) : Json := Json.mkObj [
  ("method", methodName), ("a", Json.arr (T.a.map ratsToJson).toArray), ("b", ratsToJson T.b)]

/-- The activation vocabulary used by both the parser and the convention export. -/
def activations : List Activation := [.identity, .relu]

/-- The manifest conventions and the library's named explicit methods. -/
def conventionsJson : Json := Json.mkObj (
  [("schema", toJson schema), ("method", methodName), ("width", dimToJson .width),
    ("activations", toJson (activations.map activationName)),
    ("tableaus", Json.mkObj [("euler", methodToJson euler), ("heun", methodToJson heun),
      ("rk4", methodToJson rk4)])] ++
  conventions.map fun (key, value) ↦ (key, Json.str value))

/-- The manifest of a setup, conventions included, so that the report can echo what Lean
understood. -/
def toManifest (s : Setup) : Json := Json.mkObj (
  [("schema", toJson schema), ("layers", Json.arr (s.network.map layerToJson).toArray),
    ("optimizer", methodToJson s.method),
    ("learning_rate", Json.str (toString s.rate)),
    ("repeated_sample", Json.mkObj
      [("input", ratsToJson s.input), ("target", ratsToJson s.target)])] ++
  conventions.map fun (key, value) ↦ (key, Json.str value))

/-! ## JSON to Lean -/

/-- The object has exactly the expected keys, given in sorted order. -/
def exactFields (j : Json) (expected : List String) (what : String) : Except String Unit := do
  let keys := (← j.getObj?).foldr (fun key _ acc ↦ key :: acc) []
  unless keys = expected do throw s!"unexpected {what} fields: {keys}"

/-- Read a dimension: the width as `"n"` or a fixed positive integer. -/
def dimOfJson (j : Json) : Except String Dim :=
  if j == dimToJson .width then pure .width
  else match j.getNat? with
    | .ok (d + 1) => pure (.fixed (d + 1))
    | _ => throw s!"dimensions must be positive integers or {(dimToJson .width).compress}"

/-- Read an activation by its JSON name, rejecting any not in `activations`. -/
def activationOfJson (j : Json) : Except String Activation := do
  let name ← j.getStr?
  let some a := activations.find? (fun a ↦ activationName a == name)
    | throw s!"only {" and ".intercalate (activations.map activationName)} activations are \
        supported, not {name}"
  return a

/-- Read a layer object with exactly the six fields that `layerToJson` writes. -/
def layerOfJson (j : Json) : Except String Layer := do
  exactFields j ["activation", "forward", "init_std", "input", "output", "rate_exponent"] "layer"
  return {
    input := ← dimOfJson (← j.getObjVal? "input")
    output := ← dimOfJson (← j.getObjVal? "output")
    activation := ← activationOfJson (← j.getObjVal? "activation")
    forward := ← (← j.getObjVal? "forward").getInt?
    initStd := ← (← j.getObjVal? "init_std").getInt?
    rateExponent := ← (← j.getObjVal? "rate_exponent").getInt? }

/-- Accepts exactly the strings that `ratsToJson` writes. -/
def ratOfJson (j : Json) : Except String Rat := do
  let bad :=
    s!"numbers must be strings such as \"3\" or \"-1/10\", in lowest terms, not {j.compress}"
  let .str text := j | throw bad
  let q? := match text.splitOn "/" with
    | [p] => p.toInt?.map fun (p : Int) ↦ (p : Rat)
    | [p, q] => p.toInt?.bind fun p ↦ q.toNat?.map fun q ↦ mkRat p q
    | _ => none
  match q? with
  | some q => if toString q = text then return q else throw bad
  | none => throw bad

/-- Read a JSON array, converting every element with `f`. -/
def listOfJson (f : Json → Except String α) (j : Json) : Except String (List α) := do
  (← j.getArr?).toList.mapM f

/-- Read an optimizer with exactly the fields `a`, `b` and `method`, where `method` must be
`methodName` and the coefficients exact rationals. -/
def methodOfJson (j : Json) : Except String Tableau := do
  exactFields j ["a", "b", "method"] "optimizer"
  unless (← (← j.getObjVal? "method").getStr?) = methodName do throw "unsupported optimizer method"
  return ⟨← listOfJson (listOfJson ratOfJson) (← j.getObjVal? "a"),
    ← listOfJson ratOfJson (← j.getObjVal? "b")⟩

/-- Read a manifest into a setup. Its fields, schema and conventions must be exactly the
expected ones, and the setup must lie inside the language (`Setup.problem`). -/
def ofManifest (j : Json) : Except String Setup := do
  exactFields j ["initialization", "layers", "learning_rate", "loss", "optimizer",
    "repeated_sample", "schema"] "manifest"
  unless (← (← j.getObjVal? "schema").getNat?) = schema do throw "unsupported manifest schema"
  for (key, value) in conventions do
    unless (← (← j.getObjVal? key).getStr?) = value do throw s!"unsupported {key}"
  let sample ← j.getObjVal? "repeated_sample"
  exactFields sample ["input", "target"] "sample"
  let setup : Setup := {
    network := ← listOfJson layerOfJson (← j.getObjVal? "layers")
    method := ← methodOfJson (← j.getObjVal? "optimizer")
    rate := ← ratOfJson (← j.getObjVal? "learning_rate")
    input := ← listOfJson ratOfJson (← sample.getObjVal? "input")
    target := ← listOfJson ratOfJson (← sample.getObjVal? "target") }
  if let some problem := setup.problem then throw problem
  return setup

open Std.Internal.Parsec Std.Internal.Parsec.String in
/-- Decode manifest objects before any insertion can overwrite an earlier decoded key.
Use Lean's JSON parser for strings and all primitive values. -/
partial def manifestValue : Parser Json := do
  match ← peek! with
  | '{' =>
    skip
    ws
    let mut fields : Std.TreeMap.Raw String Json := ∅
    if (← peek!) != '}' then
      repeat
        skipChar '"'
        let key ← Json.Parser.str
        if fields.contains key then fail s!"duplicate key {key}"
        ws
        skipChar ':'
        ws
        fields := fields.insert key (← manifestValue)
        if (← peek!) != ',' then break
        skip
        ws
    skipChar '}'
    ws
    return .obj fields
  | '[' =>
    skip
    ws
    let mut values := #[]
    if (← peek!) != ']' then
      repeat
        values := values.push (← manifestValue)
        if (← peek!) != ',' then break
        skip
        ws
    skipChar ']'
    ws
    return .arr values
  | _ => Json.Parser.anyCore Json.Parser.maxDepth

open Std.Internal.Parsec Std.Internal.Parsec.String in
/-- Read a complete manifest, rejecting duplicate keys at every nesting depth. -/
def parseManifest (text : String) : Except String Setup :=
  Parser.run (ws *> manifestValue <* eof) text >>= ofManifest

end JaxHPLean.Jax
