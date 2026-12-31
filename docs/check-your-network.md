# Check your own network

This page takes you from an empty file to a network that Lean has checked. On the way, you also get a certificate to replay and a report to compare later. Run every command from the folder that holds `lakefile.toml`, because the Python front end calls `lake exe scaling-certify` from that folder. The outputs below were pasted from one run on macOS arm64, and `…` marks where a line or a block was cut.

## 1. Set up

Create the Python environment as CI does, with Python 3.12 and the packages pinned in [requirements.txt](../JaxHPLean/Jax/python/requirements.txt), among them JAX 0.8.1 for the CPU. Then download the compiled Mathlib, build the library and the certifier, and put the front end on the Python path:

```sh
uv venv --python 3.12 .venv-scaling
uv pip install --python .venv-scaling/bin/python -r JaxHPLean/Jax/python/requirements.txt
.venv-scaling/bin/python -c 'import jax; print(jax.__version__)'
lake exe cache get
lake build JaxHPLean scaling-certify
export PYTHONPATH=JaxHPLean/Jax/python
```

Check: the third command prints `0.8.1`. The reader (the part of the front end that reads your JAX code) refuses any other version of JAX. The first time, the fourth and fifth commands take a while, since they download the compiled Mathlib and build the library and the certifier. On a built clone, the output of these two commands ends with `No files to download`, `Already decompressed 9211 file(s)` and `Build completed successfully (6855 jobs).`

## 2. Write the file

Keep your network in a folder of your own, for example the folder `my_networks/` inside the folder that holds `lakefile.toml`, as on this page. Save the file below as `my_networks/my_network.py`. The file is [maximal_update.py](../examples/maximal_update.py) with a ReLU after the hidden layer and the training input 1. In other words, the file is a self-contained copy of the network of [relu.py](../examples/relu.py).

```python
"""One hidden ReLU layer under muP: the network of examples/relu.py, in one file.

Run from the project root:
PYTHONPATH=JaxHPLean/Jax/python .venv-scaling/bin/python my_networks/my_network.py"""
import jax

from scaling_frontend import SGD, Hyperparameters, Weight, adapt, certify
from scaling_frontend.certify import summary


def family(n):
    """One hidden ReLU layer. The readout starts at scale 1/n."""
    def init(key):
        a, b = jax.random.split(key)
        return {"hidden": jax.random.normal(a, (n, 1)), "readout": jax.random.normal(b, (1, n)) / n}

    def apply(params, x):
        return params["readout"] @ jax.nn.relu(params["hidden"] @ x)

    return init, apply


declaration = Hyperparameters(
    {"hidden": Weight(rate_exponent=2), "readout": Weight(rate_exponent=-2)},
    "1/10", input=[1], target=["7/10"], optimizer=SGD)

if __name__ == "__main__":
    print(summary(certify(adapt(family, declaration))))
```

- `family(n)` returns `(init, apply)` at the width `n`. `adapt` calls `family` once, with `n` a symbol and not a number. Therefore your code must not need the value of `n`, and must not test, compare or convert the width either.
- `init(key)` returns the weights, nested in dicts, lists and tuples. Each leaf is one matrix, given as one draw of `jax.random.normal` (JAX's own function) in float32 or float64, times a width factor. Each weight is named by its path, such as `"hidden"`, or `"0"` for the first entry of a list.
- `apply(params, x)` maps one input vector to one output vector, and the last layer must be linear.

The reader accepts a small grammar, and every fragment in the table below is copied from an example:

| What | Written as | Example |
| --- | --- | --- |
| a layer | `params["hidden"] @ x`, or `x @ w` for a kernel stored as (input, output) | `maximal_update`, `deep_relu` |
| ReLU, right after a product | `jax.nn.relu(params["hidden"] @ x)` or `jnp.maximum(x @ w, 0)` | `relu`, `deep_relu` |
| a width factor | `/ n`, `/ jnp.sqrt(n)`, `jnp.sqrt(n) * (params["hidden"] @ x)`, `/ jnp.sqrt(h.shape[0])` | `maximal_update`, `standard`, `relu_multipliers`, `neural_tangent` |
| a draw | `jax.random.normal(a, (n, 1))`, with `a, b = jax.random.split(key)` or `keys = jax.random.split(key, 3)` | `maximal_update`, `deep_relu` |

A width factor is read exactly, as a power of `n` whose exponent is a multiple of 1/2. In `init` a width factor is the initial standard deviation of the weight, and in `apply` a width factor multiplies the layer.

The reader rejects anything else, with a message that names the construct. The most common cases are:

- any `+`, which includes biases and skip connections
- activations such as `jnp.tanh`
- random calls other than `jax.random.normal`
- a hidden size that depends on `n` but is not `n`, such as `2*n`
- the power `n ** 0.5`
- Python code that tests, compares or converts `n`, such as `if n % 2:` or `range(n)`
- a ReLU on the output, as in `jax.nn.relu(params["readout"] @ …)`, which `adapt` rejects before Lean runs, with `ValueError: the network must return one vector, the output of a linear last layer`

However, a fixed hidden size such as 3 passes `adapt`. Lean then rejects the manifest (the network as the reader read it) when you certify the network, with exit code 2 and `rejected manifest: the layers must form a chain …`. [The grammar](user-guide.md#the-grammar) in the user guide lists every accepted and every rejected construct.

The declaration at the end of the file gives only what the code does not show. The scales and multipliers come from the code.

| Field | In the file | Meaning |
| --- | --- | --- |
| `weights` | `{"hidden": Weight(rate_exponent=2), "readout": Weight(rate_exponent=-2)}` | One `Weight` per matrix, keyed by its path. `rate_exponent` is **twice** the power of `n`, i.e. the matrix trains at the rate `learning_rate * n**(rate_exponent/2)`. Here `"hidden"` trains at η·n and `"readout"` at η/n. `0` would give η, and `-1` would give η/√n. Give `rate_exponent` by keyword, as an integer. |
| `learning_rate` | `"1/10"` | The base rate η, fixed as `n` grows. The rate must be exact, i.e. an integer, a `Fraction` or a string such as `"0.1"`. A float is refused. |
| `input`, `target` | `[1]`, `["7/10"]` | The single sample on which every step is taken, with the loss `sum((prediction - target)**2) / 2`. The values must be exact, like `learning_rate`. With ReLU, `feature_learning` is proved only for the input 1. For the input `"9/10"`, the feature-learning verdict is a diagnostic. |
| `optimizer` | `SGD` | `SGD`, `HEUN`, `RK4`, or any explicit Runge–Kutta tableau `RungeKutta(a, b)`. |

Check: the next step reads the file and prints eight lines.

## 3. Run the file and read the output

```sh
.venv-scaling/bin/python my_networks/my_network.py
```

Check: eight lines, each with a constraint, the verdict (`holds`, `fails` or `unknown`), the status of the verdict and the reason:
```text
standard               fails    proved      The width exponents differ from the recipe, also after rescaling the weights. A constant factor counts towards one weight; moving it across a hidden layer is not considered.
maximal_update         holds    proved      Every width exponent equals that of the recipe.
neural_tangent         fails    proved      The width exponents differ from the recipe, …
stable_initialization  holds    proved      The expected mean square of every hidden layer is …
explosion              fails    diagnostic  Features and outputs stay bounded as the width grows. …
feature_learning       holds    proved      At the first step the mean squared movement of the …
residual_factor        fails    diagnostic  For some training data no fixed kernel describes training. …
step_size_stability    unknown  unknown     Step-size stability is proved only for a known fixed residual factor.
```

The third column is the status:

- **proved** means that a theorem in a certificate accepted by the Lean kernel backs the verdict.
- **diagnostic** means that the verdict comes from exponent arithmetic in the classification of Yang and Hu, and that classification is not proved here.
- **unknown** means that nothing is claimed, for the reason given in the last column.

`certify` raises an error if Lean fails to prove a claim. Therefore, if the eight lines are printed, every `proved` line passed the kernel. [Read a report](user-guide.md#read-a-report) in the user guide explains each constraint and each field of the full report.

## 4. When the file is rejected

When the reader rejects a file, the run stops with a traceback before Lean runs. The last line of the traceback that starts with `ValueError:` says what is wrong. Each mistake below is one change to `my_networks/my_network.py`, run as in step 3.

**`n ** 0.5` instead of `jnp.sqrt(n)`,** to start the readout at 1/√n:
```python
        return {"hidden": jax.random.normal(a, (n, 1)), "readout": jax.random.normal(b, (1, n)) / n ** 0.5}
```
```text
Traceback (most recent call last):
…
ValueError: init(key) cannot be traced with a symbolic width n: ValueError: Symbolic dimension cannot be raised to non-integer powers: 'n' ** '0.5'. Write jnp.sqrt(n) for the root of the width, and 1 / n or 1 / jnp.sqrt(n), not n ** -1. The only random draw is jax.random.normal(key, shape[, dtype]), looked up on the module jax.random when init runs, with a key from jax.random.split of the init key.
```
Fix: write `/ jnp.sqrt(n)`, with `import jax.numpy as jnp`, as in [standard.py](../examples/standard.py).

**A bias**, with `import jax.numpy as jnp` at the top:
```python
        return {"hidden": jax.random.normal(a, (n, 1)), "bias": jnp.zeros(n),
                "readout": jax.random.normal(b, (1, n)) / n}
…
        return params["readout"] @ jax.nn.relu(params["hidden"] @ x + params["bias"])
```
```text
Traceback (most recent call last):
…
ValueError: weight 'bias' is not a draw of jax.random.normal times a width factor, but the constant 0. The only random draw is jax.random.normal(key, shape[, dtype]), looked up on the module jax.random when init runs, with a key from jax.random.split of the init key.
```
A constant bias, `params["hidden"] @ x + 1`, gives `ValueError: unsupported JAX operation 'add'. A network may use matrix-vector products, multiplication and division by width factors, transposes and ReLU, written jax.nn.relu(h) or jnp.maximum(h, 0). Biases and skip connections are not supported yet.` Fix: remove the bias.

**`jax.random.uniform`, or an initializer from `jax.nn.initializers`:**
```python
        return {"hidden": jax.random.normal(a, (n, 1)), "readout": jax.random.uniform(b, (1, n), minval=-1, maxval=1) / n}
```
```text
Traceback (most recent call last):
…
ValueError: unsupported random operation 'random_bits'. The only random draw is jax.random.normal(key, shape[, dtype]), looked up on the module jax.random when init runs, with a key from jax.random.split of the init key. A raw uint32 key, jax.random.fold_in, jax.random.key inside init, uniform, truncated normal and orthogonal draws, jax.nn.initializers, and a normal bound by `from jax.random import normal` before adapt runs are outside the language.
```
`jax.nn.initializers.lecun_normal()(b, (1, n))` gives the same message. Fix: draw with `jax.random.normal` and write the scale as a width factor, as in `jax.random.normal(b, (1, n)) / n`.

**A reused key:**
```python
        return {"hidden": jax.random.normal(a, (n, 1)), "readout": jax.random.normal(a, (1, n)) / n}
```
```text
Traceback (most recent call last):
…
ValueError: the key split(key)[0] is used twice: give every draw its own key from jax.random.split
```
Fix: give each draw its own key, with `a, b = jax.random.split(key)` or with `keys = jax.random.split(key, 3)` as in [deep_relu.py](../examples/deep_relu.py). The reader also rejects a draw from `key` itself.

**A hidden size of `2 * n`, or a sample of the wrong size,** in two separate runs:
```python
        return {"hidden": jax.random.normal(a, (2 * n, 1)), "readout": jax.random.normal(b, (1, 2 * n)) / n}
    "1/10", input=[1, 0], target=["7/10"], optimizer=SGD)
```
```text
Traceback (most recent call last):
…
ValueError: weight 'hidden' has a side of size 2*n: a hidden size must be exactly n, and an input or output size a fixed integer
```
```text
Traceback (most recent call last):
…
ValueError: the sample input has size 2, but the network takes an input of size 1
```
Fix: make every hidden size `n` itself, and give the sample the same input and output sizes as the network.

**A branch on the width,** here a check that `n` is even, at the top of `init`:
```python
    def init(key):
        if n % 2:
            raise ValueError("the width must be even")
```
```text
Traceback (most recent call last):
…
ValueError: the network branches on the width: bool(mod(n, 2)) at my_network.py:14, in init(key). One trace stands for every width, so the code may not test, compare or convert n in Python: no if, range(n), int(n), float(n), math functions or comparisons on n
--------------------
For simplicity, JAX has removed its internal frames from the traceback of the following exception. Set JAX_TRACEBACK_FILTERING=off to include these.
```
Here JAX adds a note after the message. While `adapt` reads the code, `n` is a symbol, so a Python `if` would follow only one branch. Therefore the reader rejects the test itself, even if your code catches the error that the reader raises. Similarly, the reader rejects `range(n)` in `family`, and the message names the operation `operator.index(n)`. Fix: check the width outside `family`, in your training code, where `n` is a number.

## 5. Test the file

Keep the manifest (the only input of Lean), the report and the certificate:
```sh
PYTHONPATH=JaxHPLean/Jax/python:my_networks .venv-scaling/bin/python -c 'from my_network import family, declaration; from scaling_frontend import adapt; print(adapt(family, declaration).to_json(), end="")' > my_networks/my_network.json
.venv-scaling/bin/python -m scaling_frontend my_networks/my_network.json --report my_networks/my_network.report.json --emit my_networks/my_network.lean
cmp my_networks/my_network.json examples/manifests/relu.json && echo same
cmp my_networks/my_network.report.json examples/reports/relu.json && echo same
```
Check: the second command prints the eight lines of step 3, and each `cmp` prints `same`, since your network is the network of `relu.py`. In the manifest, the `/ n` of the readout appears as `"init_std": -2` (twice the power of the width). From Python, `certify(setup, emit_path)` also saves the certificate, but saves no report file.

Replay the certificate with Lean alone, then check the certificate against the manifest again:
```sh
lake env lean my_networks/my_network.lean
lake exe scaling-certify my_networks/my_network.json --report my_networks/my_network.report.json; echo "exit $?"
```
Check: there is no warning, then one line per declaration with no axiom other than `propext`, `Classical.choice` and `Quot.sound`, and finally `exit 0`.

```text
'Generated.network' does not depend on any axioms
…
'Generated.feature_learning_holds' depends on axioms: [propext, Classical.choice, Quot.sound]
exit 0
```
The replay checks the proofs about the definitions in the certificate file. Then `scaling-certify` checks that the definitions in the certificate match the manifest. The certifier exits with one of these codes:

- 0 if every claim was proved
- 1 if Lean read the manifest but a claim failed
- 2 if the arguments are wrong or Lean rejected the manifest

Instead of a nonzero exit code, `certify` and `python -m scaling_frontend` raise a `ValueError` with Lean's message. For example, Lean rejects a manifest whose rate is a float:
```sh
sed 's|"1/10"|0.1|' my_networks/my_network.json > my_networks/bad.json
lake exe scaling-certify my_networks/bad.json --report my_networks/bad.report.json; echo "exit $?"
```
```text
rejected manifest: numbers must be strings such as "3" or "-1/10", in lowest terms, not 0.1
exit 2
```
**Keep a report as a regression file.** Keep `my_networks/my_network.report.json` with your code. The report contains the manifest that Lean read, and the report is the same byte for byte on every run. `scripts/verify_fc.py` checks the reports of the examples in the same way. Later, write the report again and compare the two reports:
```sh
PYTHONPATH=JaxHPLean/Jax/python:my_networks .venv-scaling/bin/python -c 'from my_network import family, declaration; from scaling_frontend import adapt; print(adapt(family, declaration).to_json(), end="")' > my_networks/my_network.new.json
.venv-scaling/bin/python -m scaling_frontend my_networks/my_network.new.json --report my_networks/my_network.new.report.json
diff my_networks/my_network.report.json my_networks/my_network.new.report.json && echo unchanged
```
Check: the eight lines of step 3, then `unchanged`. If the report changed, `diff` shows the change and exits with 1, so the three commands can be one step of your CI. For example, if you change the `rate_exponent` of the readout from `-2` to `0`, the diff starts with `maximal_update` going from `holds` to `fails`. If you intended the change, keep the new report in place of the old report.

## 6. The examples

[examples/README.md](../examples/README.md) lists the 13 examples, with what each example shows and how many of its verdicts are proved, diagnostic and unknown. Three of the examples are closest to common needs:

- [maximal_update.py](../examples/maximal_update.py) is a linear network with two weights in a dictionary, under muP (the maximal update parametrization), and every verdict is proved.
- [deep_relu.py](../examples/deep_relu.py) shows depth, with three layers as a list of kernels in (input, output) order. The example uses `jax.random.split(key, 3)` and `jnp.maximum`.
- [relu_multipliers.py](../examples/relu_multipliers.py) is for code that scales the forward pass, and is the network of `relu` with the input factor in the code.

## 7. What the checker does not prove

The reader is exact about what it reads, and Lean proves the claims about the manifest. However, the following points are still trusted:

- that `jax.random.normal` samples independent standard Gaussians, and that the keys from `jax.random.split` are independent
- that JAX's trace of your code, with `n` a symbol, is your function at every width
- floating point, since a float constant counts as its exact binary value, and `jnp.sqrt(n)` counts as √n
- that your training loop takes the same step as `train_step`, i.e. the step of the declared optimizer on the declared sample and loss
- the declared rates, which the reader cannot see in your code

The theorems are about real arithmetic and ideal Gaussian weights. [Limitations](limitations.md) lists what else is open or assumed.
