# User guide

This guide is the reference for JaxHPLean. The guide explains how to install JaxHPLean, certify a JAX network, read a report, use the Lean library, and read the statements and the blueprint.

## Install

JaxHPLean uses Lean `v4.37.1`, Mathlib `v4.37.1` and [LeanArchitect](https://github.com/hanwenzhu/LeanArchitect) `v4.37.0`. LeanArchitect provides the tags for the [blueprint](#read-the-blueprint-and-the-website). The Python front end needs Python 3.12 and the packages pinned in [requirements.txt](../JaxHPLean/Jax/python/requirements.txt), which include JAX 0.8.1 for the CPU. The front end has been tested on macOS arm64, and CI runs the front end on Linux x86-64.

First install [elan](https://github.com/leanprover/elan) (which provides Lean and `lake`) and [uv](https://docs.astral.sh/uv/getting-started/installation/). Then run:

```sh
git clone https://github.com/KevHH/JaxHPLean.git && cd JaxHPLean
lake exe cache get      # downloads the compiled Mathlib
lake build              # builds the library and the executable scaling-check
lake build scaling-certify   # the certifier; lake exe scaling-certify also builds it when first run
uv venv --python 3.12 .venv-scaling
uv pip install --python .venv-scaling/bin/python -r JaxHPLean/Jax/python/requirements.txt
export PYTHONPATH=JaxHPLean/Jax/python
```

There is no download of compiled files for JaxHPLean itself, so Lake compiles JaxHPLean locally. Run every command from the folder that contains `lakefile.toml`, because the front end calls `lake exe scaling-certify` in that folder.

To use only the Lean library in another project, give that project the same versions of Lean and Mathlib, and add these lines to its `lakefile.toml`:

```toml
[[require]]
name = "JaxHPLean"
git = "https://github.com/KevHH/JaxHPLean.git"
rev = "v0.1.0"
```

Then run `lake update JaxHPLean` and `lake exe cache get`. The section [Use the Lean library](#use-the-lean-library) lists the modules.

## Certify a JAX network

[Check your own network](check-your-network.md) is a walkthrough of one network through every step, with the output of each command. This section is the reference.

### Write the network

Write the network as a function of the width `n` that returns `(init, apply)`. `init(key)` returns the weight matrices, nested in dicts, lists and tuples. `apply(params, x)` maps one input vector to one output vector, and the last layer of the network is linear. The [examples](../examples/README.md) show networks written in different styles.

### Declare what the code does not show

Write the declaration with `Hyperparameters`, whose arguments are `weights`, `learning_rate`, `input`, `target` and `optimizer`, in this order. The table below explains each field. For example, the declaration of [maximal_update](../examples/maximal_update.py) is:

```python
from scaling_frontend import SGD, Hyperparameters, Weight

declaration = Hyperparameters(
    {"hidden": Weight(rate_exponent=2), "readout": Weight(rate_exponent=-2)},
    "1/10", input=["9/10"], target=["7/10"], optimizer=SGD)
```

| Field | Meaning |
| --- | --- |
| `weights` | One `Weight(rate_exponent=…)` for each weight matrix, keyed by the path of the matrix in the pytree. The path joins its keys by `/`, e.g. `"hidden"` for `params["hidden"]`, `"0"` for `params[0]`, and `"layers/0"` for `params["layers"][0]`. `rate_exponent` is an integer keyword argument and equals **twice** the power of `n`, so the matrix trains at the rate `learning_rate · n^(rate_exponent/2)`. The initial scale and the multipliers are read from the code and cannot be declared. |
| `learning_rate` | The base rate η, which stays fixed as `n` grows. The rate must be exact, i.e. an integer, a `Fraction` or a string such as `"0.1"`. A float is refused. |
| `input`, `target` | The single sample on which every step is taken. The loss is `sum((prediction - target)**2) / 2`. The values must be exact, as for `learning_rate`. |
| `optimizer` | `SGD`, `HEUN`, `RK4` or any explicit Runge–Kutta tableau `RungeKutta(a, b)`. `a` lists the rows of the Butcher tableau, where row i has i entries, counting from 0. `b` lists the final weights, one for each row. For example, `HEUN` is `RungeKutta(((), (1,)), ("1/2", "1/2"))`. Give `optimizer` even for SGD. |

### Adapt and certify

`adapt(family, hyperparameters)` calls `family(n)` once, inside one JAX trace, where `n` is a symbolic dimension of `jax.export`. The trace runs `init(key)` and then `apply(params, x)` on an abstract input of the sample's size. `adapt` reads each operation of the trace once, following the grammar below, and returns a `Setup`, which holds the chain of layers with the declaration.

- Every power of `n` is read as an exact rational. Nothing is sampled or compared numerically.
- Code outside the grammar raises a `ValueError` that names the construct, in most cases from `adapt`. However, only Lean checks a few constructs, such as a fixed hidden size, and for these constructs the error comes from `certify`, with Lean's message.
- `adapt` also refuses a JAX version other than the version pinned in [requirements.txt](../JaxHPLean/Jax/python/requirements.txt), and refuses a sample that overflows or underflows at the working precision of JAX. The manifest itself keeps the exact rational sample.

`certify(setup)` writes the manifest, runs `lake exe scaling-certify` on the manifest, and returns the report as a dictionary. `certify` raises an error if Lean rejects the manifest, if Lean read a different setup from the setup in the manifest, or if Lean did not prove every claim. `certify(setup, emit_path)` also keeps the certificate. `summary(report)`, from `scaling_frontend.certify`, prints one line for each verdict.

`train_step(apply, params, n, hyperparameters)` takes one step of the declared method on the declared sample at a concrete width, for comparison with your own training loop. `train_step` combines the exact rate with the integer power of the width before rounding, and rejects an update that cannot be represented in the dtype. Nothing in `adapt` or `certify` uses `train_step`.

### The grammar

| What | Written as | Read as |
| --- | --- | --- |
| keys | `jax.random.split(key)` or `jax.random.split(key, k)`, unpacked or indexed, and split again | One key for each weight. A call with `key` itself is rejected, and so are two calls with one key. |
| a weight | `jax.random.normal(k, shape[, dtype])` in float32 or float64, times width factors, and possibly transposed or cast to a float type | One matrix, whose sides are `n` or fixed integers. The width factor of the weight is the initial standard deviation. |
| a layer | `W @ h`, `h @ W`, `W.T @ h`, `jnp.dot`, `jnp.matmul`, `jnp.einsum`, also inside `jax.jit` | One layer of the IR (the intermediate representation), with the orientation of the stored matrix. |
| ReLU | `jax.nn.relu(h)` or `jnp.maximum(h, 0)`, directly after a product | `max(h, 0)`, i.e. the activation of the layer is `relu`. |
| a width factor | `n`, `n ** k` for an integer `k ≥ 0`, `jnp.sqrt(n)`, `h.shape[0]`, `1 / n`, rational constants, and their products and quotients | Exactly `c · n^p`. In `init` the factor multiplies a weight, and in `apply` the factor multiplies a layer. The constants in `init` must multiply to 1, and so must the constants that `apply` credits to the weight. `p` must be a multiple of 1/2. |

The manifest records each `p` as the integer `2p`, i.e. twice the power of `n`, as for `rate_exponent`. For a weight in `init`, the field is `init_std`, and the weight starts with standard deviation `n^(init_std/2)`. For a layer in `apply`, the field is `forward`, and the layer multiplies its product by `n^(forward/2)`.

Everything else is rejected:

- any `+`, which rules out biases and skip connections
- other activations, such as `jnp.tanh` or `h * (h > 0)`
- loop primitives such as `jax.lax.scan`
- random calls other than `jax.random.normal`, for example `jax.random.uniform` and every initializer in `jax.nn.initializers` (including `jax.nn.initializers.normal`)
- symbolic hidden sizes other than `n`, such as `2 * n`
- `n ** 0.5` and `n ** -1` (write `jnp.sqrt(n)` and `1 / n` instead)
- code that tests, compares or converts `n` in Python, such as `range(n)`, `int(n)`, `if n > 100`, `if n % 2:` or `n == 128`
- integer arithmetic on the width in JAX, such as `jnp.asarray(n) ** 3`, which wraps around at 32 bits
- parameter containers other than dicts, lists and tuples
- a network that does not return one vector from a linear last layer, which includes a network with a ReLU on the output

A Python loop over the layers is fine, since the trace unrolls the loop.

A fixed hidden size, such as 3, passes `adapt`. However, Lean then rejects the manifest, and `certify` raises a `ValueError` with Lean's message `rejected manifest: the layers must form a chain from a fixed input size through hidden layers of width "n" to a fixed output size, with a linear last layer`.

### The trust boundary

The reader is exact about the layers (their sizes, orientations and activations) and about every `init_std` and `forward` exponent. However, the reader reads only the trace of your code, so some things are trusted and not checked:

- **JAX's tracing**: you trust that the trace with a symbolic `n` agrees with your function at every width. The reader rejects every Python test, comparison or conversion of `n` in your code. However, code that tests whether `n` is symbolic without converting the width, such as `isinstance(n, int)` or `f"{n}"`, takes the symbolic branch. Similarly, code that inspects its arguments, such as `isinstance(x, jax.core.Tracer)`, is read as the code behaves while traced, and the traced behavior can differ from eager training.
- **Custom derivative rules** of `jax.custom_jvp` and `jax.custom_vjp` are ignored, since the reader reads the primal function. Therefore, a custom rule changes your own training but leaves the certificate unchanged.
- **Floating point**: a float constant counts as its exact binary value, so `* (1 / 3)` does not cancel `* 3`. Moreover, `jnp.sqrt(n)` counts as √n, and a cast to a smaller float type counts as the identity.
- **The one trusted call** is `jax.random.normal`. You trust that the call samples independent standard Gaussians, and that the pseudorandom number generator (PRNG) gives independent keys through `jax.random.split`. The reader records the call while `init` runs, and only if the called function is JAX's own function. `jax.nn.initializers.normal` calls the internal sampler of JAX instead, so that initializer is rejected.
- **What you declare**: you trust the declared rates, optimizer and sample, and you trust that your own training loop takes the step of the declared method on the declared loss.

The theorems are about real arithmetic and ideal Gaussian weights. The section [What the checker does not prove](limitations.md#what-the-checker-does-not-prove) lists the same trusted points and the same limits of the theorems.

### From JSON

Python and Lean exchange only JSON, so another front end can write the same manifest. The commands below start from a manifest file:

```sh
lake exe scaling-certify examples/manifests/relu.json --report relu.report.json --emit relu.lean
.venv-scaling/bin/python -m scaling_frontend examples/manifests/relu.json --report relu.report.json   # the same, with a summary
lake exe scaling-certify --conventions   # the manifest conventions and the Euler, Heun and RK4 tableaus
```

The exit code of `scaling-certify` is:

- 0 if every claim was proved
- 1 if Lean read the manifest but a claim failed
- 2 if the arguments are wrong or Lean rejected the manifest

Lean rejects duplicate JSON keys, including keys in nested objects.

`--emit` writes the certificate after the checks in [Read a report](#read-a-report). Replaying the certificate with `lake env lean relu.lean` checks the proofs about the definitions in that file. To check the connection between the certificate and a manifest, run `scaling-certify` on that manifest again. Large vectors can take minutes. For example, a target of 8,192 distinct fractions took about 4.5 minutes on a shared machine.

### The language

The language of the checker covers:

- dense chains without biases, with identity or ReLU activation and one shared hidden width
- independent Gaussian initialization
- the half squared error as the loss
- SGD or any explicit Runge–Kutta method, with every step on one repeated sample

The feature-movement theorem for ReLU needs four conditions:

- one hidden ReLU layer with the width exponents of muP, up to rescaling the weights
- SGD
- scalar input and output
- the training input **1**

Other setups are accepted, but their `feature_learning` verdict is diagnostic or unknown.

### The examples

The folder [examples/](../examples) holds 13 networks written in different JAX styles. Each network comes with its manifest, report and certificate, which `scripts/verify_fc.py` regenerates and compares with the checked-in files. [examples/README.md](../examples/README.md) says what each network shows, and counts its proved, diagnostic and unknown verdicts.

## Read a report

Each constraint gets the verdict `holds`, `fails` or `unknown`, at one of three levels:

- **proved:** the verdict names a theorem in a certificate that the Lean kernel accepted. Proved verdicts are stated in terms of [Desiderata.lean](../JaxHPLean/Desiderata.lean).
- **diagnostic:** exponent arithmetic, read through a published criterion that is not proved in JaxHPLean. The classification of Yang and Hu [[YH]](main-theorems.md#references) gives the constraint verdicts, and the order conditions of Hairer, Nørsett and Wanner [[HNW]](main-theorems.md#references) give `"optimizer_order"`. However, one `explosion` diagnostic uses neither criterion and says only that the expected mean square of the output grows with the width at initialization.
- **unknown:** nothing is claimed, and the reason in the report says why.

| Constraint | Meaning |
| --- | --- |
| `standard`, `maximal_update`, `neural_tangent` | The width exponents are the exponents of the recipe, up to rescaling the weights. A width factor `n^p` in the code counts towards one weight, and the checker does not consider moving the factor across a hidden layer. |
| `stable_initialization` | The expected mean square of each hidden layer is the same at all widths, and the expected mean square of the output is bounded. |
| `explosion` | After some number of steps, the output at some input leaves every bounded set **as the width grows**. |
| `feature_learning` | **Proved:** the hidden features, measured at input 1, move by a fixed amount at the first step on the declared sample. **Diagnostic:** the hidden features move by a fixed amount for some training data and some number of steps. |
| `residual_factor` | Every step multiplies the residual on the sample by one fixed number. Note that the features can still move ([`residual_factor_allows_features`](../JaxHPLean/Desiderata.lean)). |
| `step_size_stability` | Every step multiplies the residual on the sample by one fixed number whose absolute value is below one. |

The section [Main theorems: certificates](main-theorems.md#certificates) says for which networks each verdict is proved. The other fields of the report are:

| Field | Meaning |
| --- | --- |
| `"theorem"`, `"kind"` | The certificate theorem behind the verdict, and the kind of declaration that Lean elaborated (`"theorem"` or `"def"`). A proved verdict needs a theorem for its constraint and its polarity (holds or fails). |
| `"factor"` | For `residual_factor` and `step_size_stability`, the field holds the factor that the proof uses, and Lean checks the factor against the theorem. A polynomial refutation reports the factor that does not contract. The zero sample takes priority and reports `"0"`, and so does a fit in one step ([`Desiderata.Dense.bounded_fit`](../JaxHPLean/Desiderata.lean)). If the proof rules out every factor, the field is omitted. |
| `"mean_square_exponents"` | The initialization exponents, proved in the certificate theorem `mean_square_checked`. |
| `"optimizer_order"` | Which classical order conditions the tableau meets. The field is a diagnostic, since JaxHPLean does not prove that these conditions give the order of accuracy. |
| `"manifest"`, `"declarations"` | The setup that Lean read, and the declarations of the certificate. |
| `"checked"`, `"errors"`, `"allowed_axioms"` | Whether every claim was proved, what failed, and the three axioms that a proof may use (`propext`, `Classical.choice` and `Quot.sound`). |

Before `scaling-certify` reports success, Lean compares the elaborated network, optimizer, rate and full sample with the parsed manifest. Lean also checks the full names of the public declarations added in any namespace, except the auxiliary declarations that Lean generates for expected declarations. Then Lean compares the claims with propositions elaborated independently, and audits the axioms of the claims. However, a person must still check that each claim says what its verdict says.

## Use the Lean library

`import JaxHPLean` imports the whole library, and you can also import a single module. The table lists the folders bottom-up, as in [JaxHPLean.lean](../JaxHPLean.lean), i.e. each folder uses only the folders above it. `Desiderata` uses all the folders. The namespaces do not follow the folders. All declarations are in the namespace `JaxHPLean`, inside short namespaces such as `FC`, `MuP` and `Transformer`.

| To use | Import |
| --- | --- |
| The IR of dense chains, Runge–Kutta tableaus as data, arithmetic on width exponents and the scalar model, all in core Lean only | `JaxHPLean.IR.DenseSyntax`, `JaxHPLean.IR.RungeKuttaSyntax`, `JaxHPLean.IR.DenseExponents`, `JaxHPLean.IR.ScalarModel` |
| Averages and mean squares, Gaussian moments and laws, and the sampling error of an empirical mean | `JaxHPLean.Foundations.Averages`, `JaxHPLean.Foundations.GaussianLaws`, `JaxHPLean.Foundations.SampleMean` |
| Optimizer steps without a network (AdamW, explicit Runge–Kutta steps and their stable ranges, and training through a linear constraint) | `JaxHPLean.Optimizers.AdamW`, `JaxHPLean.Optimizers.RungeKutta`, `JaxHPLean.Optimizers.Constrained` |
| Dense chains with their initialization and training, Gaussian residual networks, and layers that are linear in their parameters | `JaxHPLean.Networks.DenseStability`, `JaxHPLean.Networks.DenseTraining`, `JaxHPLean.Networks.GaussianNetwork`, `JaxHPLean.Networks.Depth`, `JaxHPLean.Networks.ConstrainedTraining` |
| The residual-chain checker and its soundness | `JaxHPLean.Checker.Soundness` |
| What a certificate imports, i.e. `JaxHPLean.Desiderata` and therefore Mathlib. The files in `Jax/` themselves use only core Lean | `JaxHPLean.Jax` |
| muP on the linear network with one hidden layer (under SGD, under Runge–Kutta methods, and for bounded steps), and muP on one ReLU layer | `JaxHPLean.MuP.LinearNetwork.Theory`, `JaxHPLean.MuP.LinearNetwork.RungeKutta`, `JaxHPLean.MuP.LinearNetwork.BoundedSteps`, `JaxHPLean.MuP.ScalarReLU.FirstStep` |
| The CompleteP transformer under AdamW | the files in `JaxHPLean/CompleteP/`, whose results are stated in Part II of `JaxHPLean.Desiderata` |
| Every desideratum, with what is proved and refuted | `JaxHPLean.Desiderata` |

`lake exe scaling-check` is a separate checker for chains of residual nodes instead of JAX code. For each of the 7 fixtures in [Checker/Fixtures.lean](../JaxHPLean/Checker/Fixtures.lean), the checker prints as JSON a bound on the growth of the expected mean square at initialization, and the obligations. The obligations are the moment contracts that you must still prove so that [`checker_sound`](main-theorems.md#the-residual-chain-checker-and-gaussian-residual-networks) makes the bound a theorem.

`lake test` builds the files in [JaxHPLeanTest](../JaxHPLeanTest), which import the library in the same way as another project would.

## Read the statements

Read [Desiderata.lean](../JaxHPLean/Desiderata.lean) first, since it is the one file that states every desideratum. Part I of the file is about dense networks, Part II about the CompleteP transformer, and Part III about layers whose weights are a linear function of fewer free parameters. The file keeps definitions, assumptions and theorems apart. The definitions claim nothing, and the theorems say what is proved or refuted. The open conjectures are in [Conjectures.lean](../Conjectures.lean), which is a separate library (see [open conjectures](limitations.md#open-conjectures)).

Every label in the blueprint starts with a prefix for the kind or the role of the entry:

| Prefix | Entry |
| --- | --- |
| `def:`, `lem:`, `thm:` | a definition, a lemma, a theorem |
| `des:` | a desideratum, which is a definition |
| `asm:` | an assumption that theorems take as a hypothesis |
| `ref:` | a refutation |
| `open:` | an open conjecture, i.e. a theorem proved by `sorry` |

When you read a statement about the transformer (Part II), check the following points:

- **Find the order of the quantifiers.** Constants written before the shape sequence, as in `∃ c K w, ∀ heads dims layers`, do not depend on width or depth. However, these constants may depend on the recipe, the variance and the two epsilons of the statement.
- **Read the event as the failure set.** Most theorems say that the probability of a bad set tends to zero. Where a proved theorem compares a remainder with a tangent, a zero tangent lies inside the bad set, so no conclusion rests on a ratio with a zero denominator.
- **See where the rate is chosen.** An `∃ η` inside the bad set means that one draw covers every rate. A `∀ η` outside the bad set means that the rate is fixed before the draw.
- **Check the growth hypotheses on width and depth.** Nearly every limit needs both width and depth to grow. However, `stable_initialization_bound` and `nonlinear_at_finite_size` hold at a finite size instead.
- **`.real`.** Some bad sets quantify over uncountably many batches or streams, so these sets may not be measurable. On a set that is not measurable, `Measure.real` is an outer measure, which is sound for the upper bounds proved here.

## Read the blueprint and the website

The [website](https://kevhh.github.io/JaxHPLean/) shows the chapters of the blueprint, each statement next to its Lean code, and a map of the dependencies. Reading the website needs no build. [LeanBrowse](https://github.com/KevHH/LeanBrowse) makes the website, and [Contributing](../CONTRIBUTING.md#the-website) says how to make the website from a clone.

- LeanBrowse and LaTeX (`\leanok`) mark a finished entry. On a desideratum, the mark means "formalized" and not "proved", because a desideratum is a definition and a definition claims nothing.
- The open conjectures are theorems proved by `sorry`, so the open conjectures show as unfinished, and so does every result that uses an open conjecture.

The blueprint has an ordinary mathematical statement for every tagged definition and result. The text of the blueprint is written in the Lean files, in LeanArchitect tags, and [the chapter index](../blueprint/src/content.tex) arranges the text in chapters. To export the blueprint as LaTeX, together with the dependencies that Lean infers, run:

```sh
lake build JaxHPLean:blueprint Conjectures:blueprint
```

The command writes the files to `.lake/build/blueprint`. When [scripts/website.sh](../scripts/website.sh) makes the website ([Contributing](../CONTRIBUTING.md#the-website)), LeanBrowse reads these files together with the chapters. In version 0.1.0, the `web` and `pdf` commands of [leanblueprint](https://github.com/PatrickMassot/leanblueprint) are not set up, since `blueprint/src` has only `content.tex` and `web.tex`. [The bibliography](references.bib) lists the works that the Lean files cite.

## Troubleshooting

| What you see | What it is, and what to do |
| --- | --- |
| `Verification requires Python assertions. Run python3 without -O.` | The checks are Python assertions. Remove `-O` and unset `PYTHONOPTIMIZE`. |
| `Unapproved proof construct in …`, from `scripts/verify.py` or `scripts/verify_fc.py` | The file contains `sorry`, `admit`, `axiom` or `native_decide` outside a comment. The scan matches whole words, so a string such as "axiom audit" also triggers the error. |
| An `AssertionError` showing two commit hashes | The installed Mathlib differs from the revision in `lake-manifest.json`. Restore `.lake/packages/mathlib` to the pinned revision, and do not run `lake update`. |
| `JSON generation was not byte-stable` | Two runs of `scaling-check` gave different output. Look in `JaxHPLean/Checker/Main.lean` for an iteration order or for new metadata. |
| `… depends on [sorryAx]`, or on another axiom, from the axiom check | A declaration uses an axiom other than the three allowed axioms. To find the lemma that brings in the axiom, run `#print axioms` on the lemmas that the declaration uses. |
| `unknown module prefix 'Conjectures'` | The Conjectures library is not in the default build. Run `lake build Conjectures` first. |
| Lake starts compiling Mathlib | The compiled Mathlib cache is missing. Stop Lake and run `lake exe cache get`. |
| `scaling-certify` exits with 2 | Lean rejected the manifest, for example because of an unknown or duplicate key. The error message gives the reason. |
| `Lean read a different setup from the one in the manifest` | Lean and Python read the manifest differently, which is a bug in JaxHPLean. Please report the bug on [the issue tracker](https://github.com/KevHH/JaxHPLean/issues). |
| `scripts/verify_fc.py` reports a stale checked-in file | A change altered a manifest, a report or a certificate. If the change is intended, run `scripts/verify_fc.py --update` and review the change with `git diff`. |
| A residual-chain fixture of `scaling-check` says `conditional` | This verdict is expected, since the executable has no access to proofs of the contracts. Read the obligations in the JSON output. |
| A factor of two, or of the width, looks wrong | Check the fan-in variance. Also check that each mean square is a mean over coordinates, and whether the activation is ReLU or squared ReLU. |

If the table does not cover your problem, `lake build 2>&1 | grep -m1 -A8 "error:"` shows the first Lean error. `python3 scripts/verify_core.py` checks the executables alone, with the Lean that is bundled. If that check passes but the build fails, the problem is in a proof that uses Mathlib and not in the checker.
