# JaxHPLean

JaxHPLean is an experimental project in [Lean 4](https://lean-lang.org) and Python about how a neural network's hyperparameters (HP) should change as the network gets wider or deeper. For example, the maximal update parametrization (muP) scales the learning rate and the initial weights with the width. CompleteP also multiplies the output of each residual branch by 1/depth.

The Python front end translates a network written in [JAX](https://github.com/jax-ml/jax) into a JSON manifest, which is the intermediate representation (IR). Lean then decides how the training of the network scales with the width. A verdict counts as proved only if the Lean kernel has checked a theorem about the network. The Lean library also proves results about depth, for transformers trained with CompleteP.

**Version 0.1.0 is experimental.** This version is meant for understanding the pipeline from JAX to Lean. The names, the manifest format and the verdicts may change. See the [release notes](docs/release-notes.md).

## From JAX to Lean

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 340}}}%%
flowchart TD
  subgraph PY["Python front end · one trace, n a symbol · exact, not proved"]
    direction LR
    J["① JAX code, width n a symbol<br/>f(x) = W₂ (W₁ x)<br/>W₁ ∈ ℝⁿˣ¹, entries 𝒩(0, 1)<br/>W₂ ∈ ℝ¹ˣⁿ, entries 𝒩(0, n⁻²)<br/>declared: rates η·n, η/n;  η = 1/10;  SGD"]
    M["② IR · manifest.json<br/>layer (d_in → d_out, φ; p, q, r):<br/>h ↦ φ(n^(p/2) · W h),  W(0) ~ 𝒩(0, n^q),<br/>learning rate η · n^(r/2)<br/>(1 → n, id; 0, 0, 2)<br/>(n → 1, id; 0, −2, −2)"]
    J -- "adapt.py reads the trace" --> M
  end

  subgraph SC["untrusted · scaling-certify · its output is checked"]
    direction LR
    N["③ Lean IR (a Setup)<br/>network : Network :=<br/>[⟨.fixed 1, .width, .identity, 0, 0, 2⟩,<br/> ⟨.width, .fixed 1, .identity, 0, −2, −2⟩]<br/>method := ⟨[[]], [1]⟩  (SGD),  rate := 1/10<br/>sample := (9/10, 7/10)"]
    C["④ certificate.lean<br/>⊢ Follows net .maximalUpdate<br/>⊢ initMeanSquareExponents net = [0, −2]<br/>⊢ StableInit net<br/>⊢ FeaturesMove net T η d<br/>⊢ ∀ κ, ¬ ResidualFactor net T η d κ"]
    N -- "Verdict.lean decides,<br/>Certificate.lean writes" --> C
  end

  subgraph TR["trusted"]
    direction TB
    K["Lean kernel<br/>axioms: propext,<br/>Classical.choice, Quot.sound"]
    L["Desiderata.lean<br/>definitions of the properties: read these<br/>library theorems: kernel-checked"]
  end

  subgraph OUT["results"]
    direction LR
    V["scripts/verify_fc.py<br/>reruns ① → ⑤ for every example,<br/>replays each certificate"]
    R["⑤ report.json · 8 verdicts<br/>maximal_update: holds, proved<br/>feature_learning: holds, proved<br/>residual_factor: fails, proved<br/>status ∈ {proved, diagnostic, unknown}"]
    V -. "compares" .-> R
  end

  PY -- "lake exe scaling-certify" --> SC
  SC -- "Lean kernel<br/>checks every proof" --> TR
  TR -- "accepted ⇒ proved" --> OUT

  style PY stroke-dasharray: 6 4
  style SC stroke-dasharray: 6 4
  style TR stroke-width: 3px
```

The figure follows the shipped example [maximal_update](examples/maximal_update.py) from JAX code to a checked Lean certificate.

1. **Read.** The reader in the Python front end traces the JAX function once, with the width n kept as a symbol. The reader accepts only calls of `jax.random.normal`, products with weight matrices, ReLU, and width factors c·n^p, and maps each of these operations exactly to the IR.
2. **Describe.** Each layer of the IR carries three integers p, q and r (`forward`, `init_std` and `rate_exponent`), which are exponents of √n. The layer multiplies the product of its weights and its input by n^(p/2), and the weights start with variance n^q and train at rate η·n^(r/2). Your JAX code gives p and q, and you declare r, the base rate η, the optimizer and the sample. In the a, b, c notation of Yang and Hu, a = −p/2, b = −q/2 and c = −r/2.
3. **Certify.** `scaling-certify` reads the manifest into Lean and decides each property by arithmetic on the exponents. The certifier then writes a certificate, i.e. Lean theorems about this one network, where net, T, η and d stand for the `network`, `method`, `rate` and `sample` of the Lean IR. The manifest is the only interface between Python and Lean, and only [Jax/Manifest.lean](JaxHPLean/Jax/Manifest.lean) decides which manifests are valid.
4. **Check.** A verdict is reported as proved only after the Lean kernel has checked the proof of the verdict. Therefore, a wrong step in the certifier only makes the kernel reject the certificate. In comparison, a diagnostic verdict is the result of arithmetic on the exponents, read through a published criterion, and is not a theorem.

What you must trust:

- The Lean kernel and the definitions in `Desiderata.lean`.
- That each certificate theorem states what its verdict says.
- That the manifest is your code. The reader is exact but not proved.
- Everything that the reader trusts, such as JAX's tracing, `jax.random.normal`, floating point, your own training loop, and the rates, the optimizer and the sample that you declare. See [what the checker does not prove](docs/limitations.md#what-the-checker-does-not-prove).

The theorems are about the real-number model of the manifest. In addition, the training properties are defined for one hidden layer with scalar input and output. For a deeper chain, the results proved on the sample (0, 0) hold for any weights, and these results say nothing about the training of the chain.

## What the repository contains

- **The checker** for JAX networks. The checker reads a small grammar of JAX exactly, namely dense chains without biases, with identity or ReLU activation and one shared hidden width. The weights are drawn by `jax.random.normal` and scaled by width factors. Training uses half squared error and SGD or any explicit Runge–Kutta method, on one repeated sample and with rates that you declare. The checker gives each of eight constraints a verdict that is proved, diagnostic or unknown.
- **Dense networks.** For any depth, stable initialization is decided exactly, and rescaling the weights leaves the training unchanged. For one hidden layer, there are results on the standard, maximal update (muP) and neural tangent recipes, and on every parametrization whose steps stay bounded. There are also results on the first step of one ReLU layer.
- **Runge–Kutta methods.** The library gives the exact stable ranges of SGD, Heun and RK4, and covers training under any explicit method.
- **Constrained layers.** Tied, symmetric and equivariant layers, whose weights are a linear function of fewer free parameters.
- **CompleteP**, for a pre-LN causal transformer trained by AdamW, as its width and depth grow. Of the three desiderata of Dey et al., the first is proved. The second desideratum is proved in parts, and the squared form printed in the paper is refuted. The third desideratum is proved for the bilinear argument of the paper, refuted for "any subset" of the parameters, and open for the last whole MLP.
- **Not there.** The checker does not handle biases, loop primitives such as `lax.scan`, or losses other than half squared error. The checker also has no proofs about the training of chains deeper than one hidden layer. For the transformer, the results do not cover real text, and most training results are for the first step on one token. See the [limitations](docs/limitations.md).

Before relying on a result:

- The [main theorems](docs/main-theorems.md) list the results with their exact assumptions and Lean names.
- Lean checks every proof. However, Lean cannot check that a definition says what its name says, so read the definitions in [Desiderata.lean](JaxHPLean/Desiderata.lean).
- No outside specialist has reviewed the statements so far. See [what has been checked](docs/limitations.md#what-has-been-checked).
- The two [open conjectures](docs/limitations.md#open-conjectures) are theorems proved by `sorry` in a separate library, `Conjectures`, that nothing else imports.

## Install and run

Install [elan](https://github.com/leanprover/elan), which provides Lean and `lake`, and install [uv](https://docs.astral.sh/uv/getting-started/installation/). Then run:

```sh
git clone https://github.com/KevHH/JaxHPLean.git && cd JaxHPLean
lake exe cache get && lake build && lake build scaling-certify
uv venv --python 3.12 .venv-scaling && uv pip install --python .venv-scaling/bin/python -r JaxHPLean/Jax/python/requirements.txt
PYTHONPATH=JaxHPLean/Jax/python .venv-scaling/bin/python examples/neural_tangent_rk4.py
```

The last command certifies one of the 13 [example networks](examples/README.md) and prints the eight verdicts for that network. To certify your own network, follow [Check your own network](docs/check-your-network.md).

JaxHPLean uses Lean `v4.37.1`, Mathlib `v4.37.1`, LeanArchitect `v4.37.0`, Python 3.12 and JAX 0.8.1 on the CPU. See the [user guide](docs/user-guide.md#install) for the details, and for how to use the Lean library in another project.

## Documentation

| Document | Read it to … |
| --- | --- |
| [Check your own network](docs/check-your-network.md) | certify your own JAX network, step by step |
| [User guide](docs/user-guide.md) | install JaxHPLean, write a network the reader accepts, read a report, use the Lean library, read the blueprint |
| [Main theorems](docs/main-theorems.md) | see the results with their assumptions and Lean names |
| [Limitations](docs/limitations.md) | know what is open, what is not proved, what differs from the papers, and what has been checked |
| [Release notes](docs/release-notes.md) | see what a version contains |
| [Contributing](CONTRIBUTING.md) | build and check the project, find your way in the folders, add a result |

## License

Apache License 2.0, see [LICENSE](LICENSE). The [website](https://kevhh.github.io/JaxHPLean/), a map of every result and its dependencies, is made by [LeanBrowse](https://github.com/KevHH/LeanBrowse) and bundles KaTeX. The axiom check is adapted from [cliquefree](https://github.com/ed359/cliquefree). [NOTICE](NOTICE) lists LeanBrowse, KaTeX and cliquefree.
