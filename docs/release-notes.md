# Release notes

## 0.1.0 (experimental)

This first version of JaxHPLean is experimental. The version is meant for understanding how JAX code becomes a JSON manifest (the intermediate representation, or IR), and then Lean verdicts and certificates. The aim is to use this pipeline to reason about how training scales with width and depth. The [README](../README.md) shows the pipeline.

### Included

- **The JAX front end.** The Python package `scaling_frontend`, in [JaxHPLean/Jax/python](../JaxHPLean/Jax/python), with 80 tests. The reader of the package traces a network once, with the width `n` as a symbol, and maps a small grammar of JAX directly to the IR. The reader reads every width factor exactly, and trusts only one call, `jax.random.normal`. Only the rates, the optimizer and the sample are declared.
- **The certifier.** The executable `scaling-certify` and its parts (the manifest reader, the verdicts and the certificates), in [JaxHPLean/Jax](../JaxHPLean/Jax).
- **Examples.** Thirteen example networks in [examples/](../examples), each with a manifest, a report and a certificate. There is also a tutorial, [Check your own network](check-your-network.md).
- **The IR.** The JSON manifest, with schema 2. [Jax/Manifest.lean](../JaxHPLean/Jax/Manifest.lean) reads the manifest into the Lean types of [JaxHPLean/IR](../JaxHPLean/IR). The manifest reader and the IR types use core Lean only.
- **The library.** The library in `JaxHPLean/` has the folders `Foundations`, `Optimizers`, `Networks`, `Checker` (with the executable `scaling-check`), `MuP` and `CompleteP`. The file [Desiderata.lean](../JaxHPLean/Desiderata.lean) states every desideratum and what is proved or refuted. The library has 141 modules and 29,429 lines.
- **The open conjectures.** The library `Conjectures` ([Conjectures.lean](../Conjectures.lean)) has two conjectures proved by `sorry`, and two corollaries proved from the two conjectures. `Conjectures` is not built by default, and is not imported by any other module.
- **Tests and checks.** The Lean tests in `JaxHPLeanTest/`, the axiom check and the comparator challenge in `Audit/`, and the replay scripts in `scripts/`.
- **The blueprint and the website.** The blueprint has a statement for every tagged definition and result. LeanBrowse makes the website from the blueprint.

The [main theorems](main-theorems.md) are listed with their assumptions.

### Known limits

- The checker reads only a narrow language of dense chains without biases, with identity or ReLU activation and one shared hidden width. Moreover, the initialization must be independent and Gaussian, the loss must be half the squared error, and training must repeat one sample.
- The training properties are defined for one hidden layer with scalar input and output, and the training verdicts are proved only in this case. For deeper chains, the training verdicts are diagnostic or unknown. The exception is the sample `(0, 0)`, where the proved verdicts hold for any weights and say nothing about training.
- The diagnostic level rests on the classification of Yang and Hu, which is not proved in JaxHPLean. Similarly, the order of accuracy of a Runge–Kutta method is only a diagnostic.
- Lean reads only the manifest. Therefore it is not proved that the JAX code, in floating point and with JAX's random numbers, computes the real-number model of its manifest. The front end reads the manifest from one symbolic trace, and the reading is exact for networks in its grammar. However, the front end trusts JAX's tracing, `jax.random.normal`, floating point, your training loop and the declared rates. See [what the checker does not prove](limitations.md#what-the-checker-does-not-prove).
- For CompleteP, most training results are about the first step on one token, with a binary vocabulary and zero weight decay. Desideratum 3 for the last whole MLP is open. Moreover, one lower bound holds only under a condition on the random draw at initialization, and this condition is not proved to be typical.
- No outside specialist has reviewed the statements. See [the full list](limitations.md) of limits.

### Checks

On 31 December 2026, with Lean and Mathlib `v4.37.1` on macOS arm64, all of the following passed:

- `lake build`, and `lake build Conjectures`, which gave exactly two `sorry` warnings (one for each conjecture).
- `lake test`, `lake lint`, and the same linters on the two executables.
- The axiom check, for the 4,774 constants of `JaxHPLean`, auxiliary constants included. These constants use no axioms other than `propext`, `Classical.choice` and `Quot.sound`. Each of the four theorems of `Conjectures` depends on `sorryAx`, and no other module imports `Conjectures`.
- The JAX workflow, which read the 13 example networks again and matched the committed manifests, reports and certificates. The workflow gave 104 verdicts, of which 83 are proved, 11 diagnostic and 10 unknown. Each certificate replayed on its own, and the 80 Python tests passed. Lean rejected a manifest with an unsupported optimizer, and all 7 tampered certificates were rejected.
- The 13 modules of the two executables, compiled with the bundled Lean alone. The 7 fixtures of `scaling-check` gave byte-stable JSON, i.e. the same bytes when run again.
- The blueprint build.
- `lake comparator --paranoid`, run without the sandbox. The comparator accepted the 19 statements of the challenge in all six kernels that ship with Lean.

On GitHub, every job of `ci.yml` passed on 31 December, including the comparator inside the sandbox. However, `lake check --paranoid` has not been run on `v4.37.1` (the command replays every exported declaration in the bundled kernels).

The numbers in this section come from the logs of these runs, which are not published. See [how to repeat these checks](../CONTRIBUTING.md#build-and-check).

### Requirements

| Package | Version |
| --- | --- |
| Lean | `v4.37.1` |
| Mathlib | `v4.37.1` |
| LeanArchitect | `v4.37.0` |
| Python | 3.12 |
| jax, jaxlib | 0.8.1 |
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| ml-dtypes | 0.7.0 |
| opt-einsum | 3.4.0 |

A project that uses the Lean library needs the same versions of Lean and Mathlib. The Python packages are pinned in [requirements.txt](../JaxHPLean/Jax/python/requirements.txt), and were tested on the CPU, on macOS arm64, and on Linux x86-64 in CI.

### Stability

Names, statements, the manifest schema, the fields of the report, the verdicts and the division into files may change without notice, so pin the tag `v0.1.0`.
