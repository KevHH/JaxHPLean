# The statements that a comparator checks

`Challenge.lean` states nineteen theorems about dense networks, each with `sorry` as its proof. `Solution.lean` imports the library, which proves the theorems, and `comparator.json` lists the theorem names. `lake comparator` then checks that the library proves exactly these statements, with no axiom beyond `propext`, `Quot.sound` and `Classical.choice`.

The layout of this folder follows the challenge-and-solution template of the comparator.

On Lean v4.37.1, the comparator accepts the challenge and the solution, both in Lean's kernel and in the five other kernels that ship with Lean. See "How far the challenge was checked".

## What is stated

| Group | Theorems |
|---|---|
| Rescaling the weights leaves training unchanged, any depth | `JaxHPLean.Desiderata.Dense.rescaled_trains_alike` |
| Exact criterion for a stable initialization, any depth | `JaxHPLean.Desiderata.Dense.stable_init_iff` |
| One hidden identity layer under any explicit Runge–Kutta method | `mup_stays_bounded`, `nt_stays_bounded`, `sp_explodes` (SGD), `mup_features_move_iff`, `nt_features_frozen`, `nt_residual_factor`, `nt_step_size_stable_iff` in the same namespace, and `JaxHPLean.RungeKutta.euler_stable_iff`, `heun_stable_iff`, `rk4_stable_iff` |
| Every width exponent of that layer whose steps stay bounded, with the exact limit computed on rationals | `bounded_stays_bounded`, `bounded_features_frozen`, `bounded_features_move_iff`, `bounded_not_residual_factor`, `growing_output_explodes` in `JaxHPLean.Desiderata.Dense` |
| What a fixed residual factor does not say and one ReLU layer | `residual_factor_allows_features`, `relu_features_move_iff` in the same namespace |

The nineteen statements are taken from Part I of `JaxHPLean/Desiderata.lean`.

The challenge leaves out the following statements:

- `StaysBounded.not_explodes` and `FeaturesFrozen.not_move`. These two theorems need no further definition and would add ten lines, but they were not on the agreed list.
- Every transformer statement of Part II. The transformer statements rest on many more definitions, and they cannot be restated on Mathlib alone without first changing the library.

No statement was weakened to fit into the challenge.

## How far the file is independent of the library

`Challenge.lean` imports nothing from the library. Instead, the challenge file writes out every definition that the nineteen statements depend on. These are 94 definitions, structures and inductive types, from the layer syntax to the Gaussian law of the weights and the Runge–Kutta step. Each definition has the same name as in the library. The source text is also the same, with the following exceptions:

- Docstrings were added.
- The `deriving` clauses of `ScalarSpec` and `RatCoef` differ. These clauses add instances that no statement uses.
- One definition, `RungeKutta.dot`, differs, as explained in "The one definition whose text differs".

As a result, the library is not trusted for what the statements mean. To check the meaning, a reader needs to read only the challenge file and Mathlib.

Comparator then protects against the following problems:

- A theorem of the library whose statement differs from the statement in `Challenge.lean`.
- A definition of the library that the nineteen statements depend on, and that differs from its copy in `Challenge.lean`. Comparator follows every constant that a statement uses, and requires each constant to be identical in the library and in the challenge file.
- An axiom other than the three allowed axioms, anywhere in the proofs, including private lemmas. This check also catches `sorry` and `native_decide`, since each of them brings in an axiom outside the allowed three.
- A proof that Lean's kernel, or one of the five other kernels, rejects.

Comparator does not protect against the following problems:

- A wrong statement. If a definition in the challenge file does not say what its docstring says, comparator does not notice the mistake. Therefore a person has to read the challenge file.
- A mistake in Mathlib's definitions, such as `gaussianReal` or `deriv`.
- Anything about the transformer, the checker, the JAX front end or the certificates.

The challenge file uses the names of the library on purpose, so that `Solution.lean` is a single import, with no second copy of the definitions and no transfer lemmas. However, the library must then compile each definition to exactly the same term as the challenge file does.

### The one definition whose text differs

The library has

```lean
def dot (c ks : List Rat) : Rat := (List.zipWith (· * ·) c ks).sum
```

in `JaxHPLean/IR/RungeKuttaSyntax.lean`, a file that imports no Mathlib. In that file, Lean finds the zero of the sum through `Zero.ofOfNat0`. With Mathlib imported, as in the challenge file, Lean finds the zero through `Rat.semiring`, which is a different term, so comparator rejects `RungeKutta.dot`. Therefore the challenge file names the instance:

```lean
def dot (c ks : List Rat) : Rat := @List.sum Rat _ Zero.ofOfNat0 (List.zipWith (· * ·) c ks)
```

With this line, all constants that the statements depend on are identical in the library and in the challenge file, and the library needs no change. If the same line were put in the library, the two source texts would agree. A check without Mathlib showed that the term in the library would stay the same, so no proof would change.

## How far the challenge was checked

On Lean and Mathlib v4.37.1, all six kernels accepted the nineteen statements. A run on macOS used `--paranoid --inadvisably-no-sandbox`, printed `Your solution is okay!` and exited with status 0. In more detail, the two Lean kernels and `nanoda` accepted the solution. `lean4lean` checked 52,572 declarations, and `con-leche` and `con-ron` each accepted 52,575 declarations. Building `Challenge` gave nineteen `sorry` warnings and no error.

`lake comparator` builds the Solution inside `bubblewrap`, a sandbox that exists only on Linux, so the run on macOS went without the sandbox. Without the sandbox, a hostile Solution could tamper with the check. The risk of tampering matters when you judge someone else's proof, and matters less for your own proof. However, only the sandboxed run is the real check. The job `comparator` in `.github/workflows/ci.yml` runs `lake comparator` inside the sandbox.

## How to run the comparator

On Linux with `bubblewrap`, from the repository root:

```sh
lake exe cache get
lake comparator --config Audit/comparator/comparator.json --paranoid
```

On macOS, add `--inadvisably-no-sandbox` to the second command.

On GitHub, the job `comparator` of `.github/workflows/ci.yml` runs the comparator on every pull request.
