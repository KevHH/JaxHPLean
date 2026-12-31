# Limitations

This page says what is open, what the checker does not prove, what differs from the papers and what has been checked, so that you know what the results do not claim.

## Open conjectures

The open conjectures are in the separate [Conjectures library](../Conjectures.lean), which you build with `lake build Conjectures`. The library contains two open theorems and two corollaries in `JaxHPLean.Desiderata.CompleteP`. Only the two open theorems use `sorry` directly, and LeanBrowse marks both as unfinished. The audit records which corollaries depend on the open theorems.

The default build excludes `Conjectures`, and no other module of the project imports the Conjectures library. Both `JaxHPLean` and the certificates must be free of `sorryAx`.

### Open theorems with `sorry` proofs

The statements concern a single token, a binary vocabulary and Gaussian initialization with variance parameter v > 0. A property holds “typically” if, under `standardLaw`, the probability that the property fails tends to zero along every path on which the channel count and the depth both grow without bound. The limit must hold for every choice of slopes and tokens. The step is the first AdamW step, with target 0, zero weight decay and a fixed rate 0 < η ≤ 1. Both epsilons are positive, and β₁, β₂ < 1.

<table>
<thead>
<tr><th>Lean name and blueprint label</th><th>Statement</th> <th>Closest proved result</th><th>What a proof needs</th></tr>
</thead>
<tbody>
<tr>
<td><code>desideratum3_last_mlp</code><br><code>open:completep-3</code></td>
<td>For the whole last MLP, including its input LayerNorm, the root mean square (RMS) of the Taylor remainder of the two logits typically exceeds a fixed positive fraction of the RMS of the tangent.</td>
<td><code>final_mlp_remainder_is_local</code> reduces the question to a projection of the raw remainder of the branch. <code>final_mlp_remainder_upper</code> gives an upper bound on the remainder.</td>
<td>Control the moving input LayerNorm. Also bound the remainder from below relative to the tangent, after projection through the final LayerNorm and the readout.</td>
</tr>
<tr>
<td><code>fixed_rate_feature_learning</code><br>Corollary of <code>open:completep-3</code></td>
<td>The same bound, but with equality allowed. A draw with zero tangent and zero remainder meets this weaker bound.</td>
<td><code>desideratum3_last_mlp_implies</code> proves that the open theorem implies the corollary.</td>
<td>The strong logit bound of the open theorem suffices, so the corollary has no proof gap of its own.</td>
</tr>
<tr>
<td><code>hidden_active_typical</code><br><code>open:hidden-active-typical</code></td>
<td>There is a single c₄ &gt; 0 such that, at initialization, the average of ReLU(yⱼ)⁴ over the hidden preactivations yⱼ of the last MLP is typically at least c₄.</td>
<td><code>mlp_initial_eighth_tendsto</code> bounds the upper tail of the eighth moment.</td>
<td>Bound the lower tail of the rectified fourth moment, for example by controlling the centered variance of the incoming stream.</td>
</tr>
<tr>
<td><code>weights_lower_bound_of_typical</code><br>Corollary of <code>open:hidden-active-typical</code></td>
<td>With the input LayerNorm held fixed, the unscaled output of the branch typically has a remainder with RMS at least cη³ and a tangent with RMS at most Kη. The constants c &gt; 0 and K do not depend on the rate or the shape.</td>
<td><code>weights_remainder_lower</code> controls the failures on draws with active hidden units.</td>
<td>Show that draws without active hidden units are rare. Then the union bound controls all failures.</td>
</tr>
</tbody>
</table>

The closest proved lower bound, [`weights_remainder_lower`](../JaxHPLean/Desiderata.lean), covers the two matrices and the two biases of the last MLP before the 1/depth factor. More precisely, the probability that a draw has active hidden units **and** misses the bound tends to zero. Therefore, the bound gives no guarantee if active hidden units become rare. Besides active hidden units, the bound needs the loss gradient and the branch output to be nearly orthogonal. This second condition is already typical by [`decoupled_law`](../JaxHPLean/CompleteP/Weights/WeightTypical.lean). However, even an unconditional bound on the branch would leave the projection to the logits and the moving input LayerNorm to handle.

### Open questions not stated in Lean

<table>
<thead><tr><th>Where</th><th>Unresolved question</th></tr></thead>
<tbody>
<tr>
<td><a href="../JaxHPLean/MuP/LinearNetwork/BoundedSteps.lean">Bounded steps</a></td>
<td>Can the output of the scalar linear network stay bounded in probability when <code>boundedSteps</code> fails? The condition suffices, but whether the condition is also necessary is open.</td>
</tr>
<tr>
<td><a href="../blueprint/src/content.tex">Residual factors and step-size stability</a></td>
<td>Consider bounded steps outside the fixed-factor and exact-fit cases, and suppose that the first three limiting residuals do not rule out a common factor. Does a single factor then work at every step, and can that factor be chosen with absolute value below one?</td>
</tr>
<tr>
<td><a href="../JaxHPLean/Desiderata.lean"><code>no_common_rate</code></a></td>
<td>Consider tensor-product layers with p = m² parameters per output and linear layers with q = m parameters per output. Do these layers have the first Adam movements and the bounds on feature size that the theorem assumes? Under these assumptions, the theorem proves that the rates of the two kinds of layer are arithmetically incompatible.</td>
</tr>
<tr>
<td><a href="../JaxHPLean/Desiderata.lean"><code>implementations_same_law</code>, <code>preconditioner_necessary</code>, <code>preconditioner_necessary_of</code></a></td>
<td>Does equality of the training laws alone force equal preconditioners? The converse proved here starts from the same weights, and assumes equal one-step updates for every constant backward pass.</td>
</tr>
<tr>
<td><a href="../JaxHPLean/Jax/Verdict.lean"><code>explosionVerdict</code></a></td>
<td>Suppose that, at initialization, the expected mean square of the output grows with the width. Does the output itself then escape every fixed bound in probability? A growing expectation alone does not rule out that the growth comes from rare large draws. For the scalar linear model, the case of a positive initial output exponent has a separate proof.</td>
</tr>
<tr>
<td>Whole transformer branches</td>
<td>For whole branches other than the last MLP, does a fixed positive fraction of the logit tangent survive as a remainder as the width and the depth grow? <code>nonlinear_at_finite_size</code> does not give a uniform bound. The claim for every subset of the parameters is already refuted by the output biases of the last MLP.</td>
</tr>
<tr>
<td><a href="#what-the-checker-does-not-prove">JAX implementation assumptions</a></td>
<td>Is the JAX trace with a symbolic width the user's function at every width? Does the user's own training loop implement the declared step, loss and derivatives? The JAX reader trusts that the answer to both questions is yes. Moreover, the reader reads floating-point constants as exact rationals, and reads <code>jax.random.normal</code> as independent Gaussians.</td>
</tr>
<tr>
<td>Residual-chain checker</td>
<td>Do the integrability, pairing and moment bounds in <code>ContractsHold</code> hold for a given network? The checker proves an implication that takes these facts as hypotheses, so each application must supply the facts.</td>
</tr>
</tbody>
</table>

### Known results cited and not formalized

<table>
<thead><tr><th>Source</th><th>What the certifier treats as diagnostic</th></tr></thead>
<tbody>
<tr>
<td>Yang and Hu, <em>Feature Learning in Infinite-Width Neural Networks</em>, Definition 3.2 and Theorems 3.3, 3.4, 3.6 and 3.8, cited in <a href="../JaxHPLean/IR/DenseExponents.lean">DenseExponents.lean</a></td>
<td>The width exponents predict stability during SGD, nontrivial movement of the output, feature learning and the kernel regime. The classification assumes tanh or smoothed ReLU. For linear activations, the split into feature learning and the kernel regime need not hold. However, the library proves the stable initialization test of the classification separately.</td>
</tr>
<tr>
<td>Hairer, Nørsett and Wanner, <em>Solving Ordinary Differential Equations I</em>, §II.2, cited in <a href="../JaxHPLean/IR/RungeKuttaSyntax.lean">RungeKuttaSyntax.lean</a></td>
<td>Butcher's order conditions up to order four imply the corresponding accuracy on nonlinear problems. Lean checks the algebraic conditions, and proves the formula for the stability polynomial of the linear test equation.</td>
</tr>
</tbody>
</table>

Generated certificates label diagnostics and unknown verdicts `NOT PROVED`. An unknown verdict makes no prediction, but records where the available theorems and diagnostics stop.

## What the checker does not prove

A certificate makes claims about the network in its manifest. Lean proves these claims in real arithmetic and with ideal Gaussian weights. The JAX front end (the reader) reads the manifest from your code exactly, by a small [grammar](user-guide.md#the-grammar). However, the reading is not proved, and the reading rests on the following points:

- **Code that tests whether `n` is symbolic takes its symbolic branch.** `adapt` traces the code once, with `n` a symbol, and rejects every Python test, comparison or conversion of `n`, such as `if n % 128:`, `n == 128` or `int(n)`. However, the reader cannot catch code that asks whether `n` is symbolic without converting it, such as `isinstance(n, int)` or `f"{n}"`, and reads the code on its symbolic branch.
- **Code that inspects tracers is read as traced.** `apply` runs on an abstract input. Therefore, code that tests `isinstance(x, jax.core.Tracer)`, or reads `x` only when it is concrete, can behave differently in eager training.
- **Custom derivative rules are ignored.** For `jax.custom_jvp` and `jax.custom_vjp`, the reader reads only the primal function, so a custom rule changes your own training but not the certificate.
- **Floats count as their exact binary values, and lossy casts as the identity.** The reader reads a float constant as the rational number that the float stores, so `* (1 / 3)` does not cancel `* 3`. Similarly, `jnp.sqrt(n)` counts as √n, and a cast to a smaller float type changes nothing.
- **`jax.nn.initializers.normal` is rejected.** This initializer calls JAX's internal sampler instead of `jax.random.normal`, which the reader records. Therefore, the initializer is reported as an unsupported random operation, like the other initializers.
- **Trusted, not checked.** The reader trusts the following points without a check:
  - `jax.random.normal`, which is JAX's own function in float32 or float64, gives independent standard Gaussians.
  - JAX's tracing is correct, i.e. the trace with a symbolic `n` is your function at every width.
  - Floating-point arithmetic.
  - The PRNG gives independent keys from `jax.random.split`.
  - Your own training loop takes the step of the declared method on the declared sample and loss, as `train_step` does.
  - The declared rates. The reader cannot see the rates in your code.

Lean does not check that a certificate theorem states what the verdict of the certificate says, so a person must read the theorem. Lean also does not check the criterion behind a diagnostic verdict. The training properties are defined for one hidden layer ([Desiderata.lean](../JaxHPLean/Desiderata.lean), Part I). For a deeper chain, the results on the sample (0, 0) hold for any weights, so these results say nothing about the training of the chain.

## What differs from the papers

As printed, some desiderata of Dey et al. [[D]](main-theorems.md#references) contain mistakes, or need a hypothesis that the paper does not state. Each case below is a theorem in [Desiderata.lean](../JaxHPLean/Desiderata.lean), and the section on [the CompleteP transformer](main-theorems.md#the-completep-transformer) lists these theorems with the other results.

- As printed, Desideratum 2 gives a squared scale of order 1/L, which cannot hold for attention (`desideratum2_printed_fails`). The mean squared movement is at most of order 1/L². This bound agrees with Eq. 6 of the paper, where each coordinate moves by order 1/L.
- Desideratum 3 for "any subset" of the parameters fails, because the output biases of the last MLP are lazy (`desideratum3_fails_for_biases`).
- The biases of the key projections never train (`key_bias_never_moves`), so no true statement can require every tensor to move.
- Labels close to the initial prediction make every branch lazy (`matched_labels_are_lazy`), so Desideratum 3 needs a hypothesis on the data.

The classification of Yang and Hu [[YH]](main-theorems.md#references) is stated for tanh and smoothed ReLU. The certifier applies the classification to identity and ReLU layers as a diagnostic only (see [Known results cited and not formalized](#known-results-cited-and-not-formalized)).

## What has been checked

No outside specialist has reviewed the statements. The table below lists the machine checks.

| Check | What it shows | Run by |
| --- | --- | --- |
| The Lean kernel | Every proof of the library and of the tests | `lake build`, `lake test`, in CI |
| [The axiom check](../CONTRIBUTING.md#the-axiom-check) | No declaration of `JaxHPLean`, including private declarations, uses an axiom beyond `propext`, `Classical.choice` and `Quot.sound`. Every theorem of `Conjectures` depends on `sorryAx`, and no other module imports `Conjectures`. | `scripts/verify.py`, in CI |
| The executables | The files of the executables compile with the bundled Lean alone. The 7 fixtures of `scaling-check` give byte-stable JSON. | `scripts/verify.py`, `scripts/verify_core.py`, in CI |
| The JAX workflow | The 13 example networks are read again, and give the committed manifests, reports and certificates. Each certificate replays on its own, and the Python tests pass. Lean rejects a manifest outside the language and 7 tampered certificates. | `scripts/verify_fc.py`, in CI |
| The front end on generated networks | Each seeded random network over the grammar gives the manifest that independent oracles compute, and Lean accepts the manifest. Edits that leave the grammar are rejected. The test uses 30 networks in `scripts/verify_fc.py` and 90 in CI. | [test_converter_grammar.py](../JaxHPLean/Jax/python/tests/test_converter_grammar.py) |
| The linters | The linters that Mathlib uses, on the library and the two executables | `lake lint` and `runLinter`, in CI |
| [The comparator](../Audit/comparator/README.md) | The library proves exactly 19 statements that are restated with Mathlib alone, in the six kernels that ship with Lean | `lake comparator`, in CI inside the sandbox |

The [release notes](release-notes.md#checks) give the results of the last run on macOS, and the results of `ci.yml` on GitHub.
