"""Random networks over the whole language that `adapt` accepts, checked against oracles
that share no code with the converter.

Each case is a seeded random network rendered as the source a user would write: `family(n)`
with its initializer and forward function, a training loop with one learning rate per
weight, and the declaration. For each case:

  a. the IR, run by the interpreter in this file on the same weights, computes the JAX
     function at concrete widths, which `adapt` never traces (it traces a symbolic n);
  b. the exponents in the manifest are the measured width scaling of the initial weights,
     of the multipliers and of one update of the user's training loop;
  c. Lean accepts the manifest, echoes it, reports no errors, and the certificate replays;
  d. small edits that leave the language are rejected with a reason, never turned into a
     different manifest.

The generator only steers: what a manifest should say is computed here from the rendered
code, under the conventions documented in `adapt.py`, and Lean alone judges the network.
The numeric oracles b are an independent check of the symbolic reading.

    SCALING_CONVERTER_CASES=200 SCALING_CONVERTER_SEED=7 \\
        PYTHONPATH=JaxHPLean/Jax/python .venv-scaling/bin/python -m unittest \\
        discover -s JaxHPLean/Jax/python/tests -p test_converter_grammar.py

`SCALING_CONVERTER_REPLAY_EVERY` sets how often a certificate is also replayed standalone
(1 replays every case). A failure names the seed and the case, and prints the source.
"""
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass, field, fields
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from scaling_frontend import adapt
from scaling_frontend.adapt import Layer
from scaling_frontend.certify import ROOT, certify_file, run_certifier

jax.config.update("jax_enable_x64", True)

SEED = int(os.environ.get("SCALING_CONVERTER_SEED", "20261231"))
CASES = int(os.environ.get("SCALING_CONVERTER_CASES", "30"))
REPLAY_EVERY = int(os.environ.get("SCALING_CONVERTER_REPLAY_EVERY", "5"))

# JSON keys and the Weight keyword. protocol.py defines no constants for them, so these
# literals are unavoidable. A parallel change renames the layer's rate exponent
# test_key_table compares them with the front end, so a rename fails there first.
RATE_KEY = "rate_exponent"       # literal: manifest layer key and field of adapt.Layer
RATE_ARGUMENT = "rate_exponent"  # literal: keyword of declare.Weight
LAYER_KEYS = ("input", "output", "activation", "forward", "init_std", RATE_KEY)  # literals

UNIT = 2.0 ** -53  # unit roundoff of float64
# Independent Gaussian entries: a mean square of N entries over its expectation has the
# Chernoff tails exp(-N (v - 1 - log v) / 2). Each slope bound holds with probability at
# least 1 - FALSE_ALARM, so a default run (about a hundred weights) fails by chance with
# probability below 1e-7.
FALSE_ALARM = 1e-9
INIT_WIDTHS = (32, 128, 512)
INIT_ENTRIES = 4096          # pooled entries of the smallest weight at each width
FUNCTION_WIDTHS = (7, 37, 300)  # adapt traces no concrete width
FORWARD_WIDTHS = (12, 48, 192)
RATE_WIDTHS = (16, 64, 256)

STRUCTURES = ("dict", "list", "nested", "layers", "tuple")
MODES = ("random", "standard", "maximal_update", "neural_tangent")
OPTIMIZERS = ("SGD", "HEUN", "RK4", "tableau")
NAMES = ("embed", "hidden", "mixer", "proj", "trunk", "dense", "readout", "head", "out", "core",
         "a", "z", "w_in", "w_out", "layer")
PRODUCTS = {
    "oi": ("{w} @ {v}", "jnp.dot({w}, {v})", "jnp.matmul({w}, {v})",
           'jnp.einsum("oi,i->o", {w}, {v})', "{v} @ {w}.T", "matvec({w}, {v})"),
    "io": ("{v} @ {w}", "jnp.dot({v}, {w})", "{w}.T @ {v}", 'jnp.einsum("i,io->o", {v}, {w})',
           "vecmat({v}, {w})")}
RELUS = ("jax.nn.relu({z})", "jnp.maximum({z}, 0)", "jnp.maximum(0.0, {z})",
         "jax.jit(jax.nn.relu)({z})")
KEYS = ("split", "unpack", "chain")  # chain: key, k = jax.random.split(key) per layer
INITS = ("normal", "scale_first")

HEADER = '''\
import collections
import math
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np

from scaling_frontend import HEUN, RK4, SGD, Hyperparameters, RungeKutta, Weight


@jax.jit
def matvec(w, h):
    return w @ h


@jax.jit
def vecmat(h, w):
    return h @ w

'''


# ---------------------------------------------------------------------------------------
# The generator. A Spec is the ground truth of one case: layers in evaluation order, each
# with the pytree path, storage layout and code style of its weight.

@dataclass
class LayerSpec:
    fan_in: object  # an int or "n"
    fan_out: object
    activation: str
    init_std: int
    forward: int
    rate: int
    path: tuple = ()
    stored: str = "oi"  # "oi": (output, input) as in W @ h; "io": (input, output) as in h @ W
    product: str = ""
    relu: str = ""
    init: str = ""
    factors: list = field(default_factory=list)  # (slot, kind, value, style), slot of THIS line
    inline: bool = True


@dataclass
class Spec:
    seed: str
    layers: list
    d_in: int
    d_out: int
    structure: str
    mode: str
    keys: str
    rate: Fraction
    eta: str
    optimizer: str
    tableau: tuple
    sample: tuple
    jit_apply: bool
    jit_init: bool
    tags: set = field(default_factory=set)


def credited(layers, k, slot):
    """The layer whose multiplier a factor joins (adapt.py, `_Signal`). A factor on the signal
    entering layer k follows layer k - 1: after a ReLU it waits for the next weight, after an
    identity layer it scales that layer's product. Any other factor belongs to its own layer."""
    if slot == "before" and k > 0 and layers[k - 1].activation == "identity":
        return k - 1
    return k


def recipe(mode, first, last, rng):
    """(init_std, forward, rate) steering the generator towards each named recipe."""
    if mode == "standard":
        return (0 if first else -1), 0, 0
    if mode == "maximal_update":
        return (0 if first else -2 if last else -1), 0, (2 if first else -2 if last else 0)
    if mode == "neural_tangent":
        return 0, (0 if first else -1), 0
    return rng.randint(-3, 1), rng.randint(-2, 2), rng.randint(-3, 3)


def split(rng, total):
    """Random integer parts summing to `total`."""
    if total == 0:
        return []
    if rng.random() < 0.5:
        return [total]
    a = rng.choice([p for p in range(-2, 3) if p not in (0, total)])
    return [a, total - a]


def generate(seed, index):
    """The case `index` of the run with `seed`. Coverage-critical choices cycle with index."""
    rng = random.Random(f"{seed}:{index}")
    depth = rng.choice((2, 2, 2, 3, 3, 4, 5))
    d_in, d_out = rng.choice((1, 1, 2, 3)), rng.choice((1, 1, 2))
    mode = MODES[index % len(MODES)]
    activations = [rng.choice(("identity", "relu")) for _ in range(depth - 1)] + ["identity"]
    layers = []
    for k, activation in enumerate(activations):
        fan_in = d_in if k == 0 else "n"
        fan_out = d_out if k == depth - 1 else "n"
        s, f, r = recipe(mode, k == 0, k == depth - 1, rng)
        stored = rng.choice(("oi", "io"))
        init = rng.choice(INITS)
        layers.append(LayerSpec(fan_in, fan_out, activation, s, f, r, stored=stored,
                                product=rng.choice(PRODUCTS[stored]), relu=rng.choice(RELUS),
                                init=init, inline=rng.random() < 0.5))
    for k, layer in enumerate(layers):
        slots = [(k, "matrix"), (k, "post")]
        if k == 0 or layers[k - 1].activation == "relu":
            slots.append((k, "before"))
        if k + 1 < depth and layer.activation == "identity":
            slots.append((k + 1, "before"))
        parts = split(rng, layer.forward)
        if rng.random() < 0.3:  # a power and its inverse, possibly on different lines
            p = rng.choice((1, 2))
            parts += [p, -p]
        for p in parts:
            j, slot = rng.choice(slots)
            layers[j].factors.append((slot, "power", p, rng.random()))
        if rng.random() < 0.25:  # a constant and its inverse, as in (3 * W) @ h / 3
            c = rng.choice((2.0, 3.0, 0.5, 10.0))
            for kind in ("times", "over"):
                j, slot = rng.choice(slots)
                layers[j].factors.append((slot, kind, c, rng.random()))
        rng.shuffle(layer.factors)
    credit = [0] * depth
    for j, layer in enumerate(layers):
        for slot, kind, value, _ in layer.factors:
            if kind == "power":
                credit[credited(layers, j, slot)] += value
    assert credit == [layer.forward for layer in layers]
    structure = STRUCTURES[index % len(STRUCTURES)]
    assign_paths(rng, layers, structure)
    optimizer = OPTIMIZERS[index % len(OPTIMIZERS)]
    tableau = ()
    if optimizer == "tableau":
        stages = rng.randint(2, 4)
        coefficient = lambda: Fraction(rng.randint(-3, 3), rng.randint(1, 5))
        tableau = (tuple(tuple(coefficient() for _ in range(i)) for i in range(stages)),
                   tuple(coefficient() for _ in range(stages)))
    rate = Fraction(rng.randint(1, 9), rng.choice((1, 2, 3, 4, 5, 7, 8, 10, 20)))
    sample = (tuple(Fraction(rng.randint(-4, 4), rng.randint(1, 4)) for _ in range(d_in)),
              tuple(Fraction(rng.randint(-4, 4), rng.randint(1, 4)) for _ in range(d_out)))
    eta = rng.choice((repr(float(rate)), f"{rate.numerator} / {rate.denominator}"))
    return Spec(f"{seed}:{index}", layers, d_in, d_out, structure, mode, rng.choice(KEYS), rate,
                eta, optimizer, tableau, sample, rng.random() < 0.3, rng.random() < 0.2)


def assign_paths(rng, layers, structure):
    """Pytree paths, in an order unrelated to the evaluation order for dictionaries."""
    depth = len(layers)
    if structure == "dict":
        names = rng.sample(NAMES, depth)
        paths = [(name,) for name in names]
    elif structure in ("list", "tuple"):
        paths = [(i,) for i in range(depth)]
    elif structure == "layers":
        leaf = rng.choice(("w", "kernel"))
        paths = [(i, leaf) for i in range(depth)]
    else:  # nested: an input weight, a list of hidden weights, an output weight
        first, middle, last = rng.sample(("input", "blocks", "output", "stem", "head"), 3)
        paths = [(first,)] + [(middle, i) for i in range(depth - 2)] + [(last,)]
    for layer, path in zip(layers, paths):
        layer.path = path


def declared_path(path):
    return "/".join(map(str, path))


# ---------------------------------------------------------------------------------------
# Rendering a Spec as source code. `Mutation` holds the edits of part d.

@dataclass
class Mutation:
    name: str
    expect: str  # regex for the rejection
    activation: dict = field(default_factory=dict)    # layer -> code with {z}
    after: dict = field(default_factory=dict)         # layer -> extra lines after it
    factor: dict = field(default_factory=dict)        # layer -> extra multiplier code
    weight: dict = field(default_factory=dict)        # layer -> other layer whose weight it uses
    size: dict = field(default_factory=dict)          # boundary after layer -> size code
    init: dict = field(default_factory=dict)          # layer -> initializer code with {key} {shape}
    key: dict = field(default_factory=dict)           # layer -> key code
    returned: str = "{z}"
    extra_leaf: bool = False
    declaration: dict = field(default_factory=dict)   # path -> Weight code, None drops it
    extra_weight: bool = False
    rate: str = None
    sample: tuple = None
    optimizer: str = None
    jit_apply: bool = None
    container: str = None  # init returns this code with {params}; apply first runs `unwrap`
    unwrap: str = None


def number(rng, q):
    """An exact number as a user might write it."""
    options = [f'"{q}"', f"Fraction({q.numerator}, {q.denominator})"]
    if q.denominator == 1:
        options.append(str(q.numerator))
    d = q.denominator
    while d % 2 == 0:
        d //= 2
    while d % 5 == 0:
        d //= 5
    if d == 1:
        options.append(f'"{Decimal(q.numerator) / Decimal(q.denominator)}"')
    return rng.choice(options)


def std_code(rng, s):
    """Code for the standard deviation n^(s/2), in the grammar of the reader."""
    return rng.choice({-1: ("(1 / jnp.sqrt(n))",), -2: ("(1 / n)",), 1: ("jnp.sqrt(n)",),
                       2: ("n",)}.get(s, ()) + (f"jnp.sqrt(n) ** {s}",))


def power_code(rng, p, tags):
    """Code for the factor n^(p/2), as a multiplier, in the grammar of the reader."""
    options = {1: ("jnp.sqrt(n)", "jnp.sqrt(1.0 * n)"), 2: ("n", "jnp.sqrt(n) ** 2"),
               -1: ("(1 / jnp.sqrt(n))", "jnp.sqrt(n) ** -1"),
               -2: ("(1 / n)", "jnp.sqrt(n) ** -2")}.get(p, (f"jnp.sqrt(n) ** {p}",))
    code = rng.choice(options)
    tags.add("power:" + code)
    return code


def scale(rng, expression, kind, value, tags, shape_of=None):
    """Multiply an expression by a factor, in one of the ways people write it."""
    if kind == "power":
        if shape_of and value in (1, -1, 2, -2) and rng.random() < 0.75:
            tags.add("factor:shape")  # the width read from the signal, as in h.shape[0]
            root = f"{shape_of}.shape[0]" if abs(value) == 2 else f"jnp.sqrt({shape_of}.shape[0])"
            return f"{expression} * {root}" if value > 0 else f"{expression} / {root}"
        style = rng.choice(("right", "left", "divide"))
        tags.add("factor:" + style)
        if style == "divide":
            return f"{expression} / {power_code(rng, -value, tags)}"
        code = power_code(rng, value, tags)
        return f"{code} * {expression}" if style == "left" else f"{expression} * {code}"
    tags.add("factor:constant")
    if kind == "times":
        return rng.choice((f"{value!r} * {expression}", f"{expression} * {value!r}"))
    # A float is read as its exact binary value: * (1 / 3.0) would not cancel * 3.0.
    exact = Fraction(1 / value) * Fraction(value) == 1
    return rng.choice((f"{expression} / {value!r}",) + (f"{expression} * (1 / {value!r})",) * exact)


def wrap(code):
    return code if re.fullmatch(r"[\w.\[\]\"']+", code) else f"({code})"


def access(path):
    return "params" + "".join(f"[{c!r}]".replace("'", '"') for c in path)


def render(spec, mutation=None):
    """The source of one case: family(n), learning_rates(n), sgd_update and the declaration.
    Rendering is seeded by the case, so a mutation changes only what it names. The constructs
    used by an unmutated rendering are recorded in spec.tags."""
    m = mutation or Mutation("none", "")
    rng = random.Random(spec.seed + ":render")
    tags = spec.tags if mutation is None else set()
    layers = spec.layers
    depth = len(layers)
    sizes = {k: m.size.get(k, "n") for k in range(depth - 1)}

    def shape(k):
        layer = layers[k]
        rows = str(spec.d_out) if k == depth - 1 else sizes[k]
        cols = str(spec.d_in) if k == 0 else sizes[k - 1]
        return f"({rows}, {cols})" if layer.stored == "oi" else f"({cols}, {rows})"

    def key(k):
        if k in m.key:
            return m.key[k]
        return {"split": f"keys[{k}]", "unpack": f"k{k}", "chain": f"k{k}"}[spec.keys]

    def leaf(k):
        layer = layers[k]
        s = layer.init_std
        if k in m.init:
            return m.init[k].format(key=key(k), shape=shape(k))
        tags.add("init:" + layer.init)
        draw = f"jax.random.normal({key(k)}, {shape(k)})"
        if layer.init == "normal":
            if s == 0:
                return draw
            suffix = rng.choice((f" * jnp.sqrt(n) ** {s}",) + {
                -1: (" / jnp.sqrt(n)",), -2: (" / n",), 1: (" * jnp.sqrt(n)",), 2: (" * n",),
                -3: (" / (n * jnp.sqrt(n))",)}.get(s, ()))
            return draw + suffix
        return draw if s == 0 else f"{std_code(rng, s)} * {draw}"

    def tree(values):
        """The pytree of the case with one value per layer, in its structure."""
        by_path = {layer.path: v for layer, v in zip(layers, values)}
        if spec.structure in ("list", "tuple"):
            items = ", ".join(by_path[(i,)] for i in range(depth))
            return f"[{items}]" if spec.structure == "list" else f"({items},)"
        if spec.structure == "layers":
            name = layers[0].path[1]
            return "[" + ", ".join(f'{{"{name}": {by_path[(i, name)]}}}' for i in range(depth)) + "]"
        if spec.structure == "dict":
            order = list(range(depth))
            rng.shuffle(order)
            return "{" + ", ".join(f'"{layers[i].path[0]}": {values[i]}' for i in order) + "}"
        first, last = layers[0].path[0], layers[-1].path[0]
        middle = layers[1].path[0] if depth > 2 else None
        groups = [(first, values[0]), (last, values[-1])]
        if middle is not None:
            groups.append((middle, "[" + ", ".join(values[1:-1]) + "]"))
        rng.shuffle(groups)
        return "{" + ", ".join(f'"{name}": {value}' for name, value in groups) + "}"

    lines = [HEADER, "def family(n):", "    def init(key):"]
    if spec.keys == "split":
        lines.append(f"        keys = jax.random.split(key, {depth})")
    elif spec.keys == "unpack":
        lines.append("        " + ", ".join(f"k{k}" for k in range(depth))
                     + f" = jax.random.split(key, {depth})")
    else:
        lines += [f"        key, k{k} = jax.random.split(key)" for k in range(depth)]
    params = tree([leaf(k) for k in range(depth)])
    mapping = spec.structure in ("dict", "nested")
    if m.extra_leaf:
        unused = f"jax.random.normal(jax.random.split(key, {depth + 1})[{depth}], (n, n))"
        params = (f'{{**{params}, "unused": {unused}}}' if mapping
                  else f'{{"layers": {params}, "unused": {unused}}}')
    lines.append(f"        return {m.container.format(params=params) if m.container else params}")
    lines += ["", "    def apply(params, x):", "        h = x"]
    if m.unwrap:
        lines.append(f"        params = {m.unwrap}")
    if m.extra_leaf and not mapping:
        lines.append('        params = params["layers"]')
    for k, layer in enumerate(layers):
        w = access(layers[m.weight.get(k, k)].path)
        v = "h"
        statements = []
        post_lines = []
        for slot, kind, value, _ in layer.factors:
            if slot == "matrix":
                tags.add("slot:matrix")
                w = f"({scale(rng, w, kind, value, tags)})"
        for slot, kind, value, _ in layer.factors:
            if slot == "before":
                tags.add("slot:before-" + ("input" if k == 0 else layers[k - 1].activation))
                if layer.inline:
                    v = f"({scale(rng, v, kind, value, tags)})"
                else:
                    width = "h" if layer.fan_in == "n" else None  # may read n as h.shape[0]
                    statements.append(f"h = {scale(rng, 'h', kind, value, tags, width)}")
        z = layer.product.format(w=w, v=v)
        tags.add(f"product:{layer.stored}:{layer.product}")
        for slot, kind, value, _ in layer.factors:
            if slot == "post":
                tags.add("slot:post")
                if layer.inline:
                    z = scale(rng, wrap(z), kind, value, tags)
                else:
                    width = "h" if layer.fan_out == "n" else None  # may read n as h.shape[0]
                    post_lines.append(f"h = {scale(rng, 'h', kind, value, tags, width)}")
        if k in m.factor:
            z = f"{m.factor[k]} * {wrap(z)}"
        activation = layer.activation
        if k in m.activation:
            code = m.activation[k]
            post_lines.append(f"h = {code.format(z='h')}")  # its own line: {z} may repeat
            code = "{z}"
        elif activation == "relu":
            code = layer.relu
            tags.add("relu:" + layer.relu)
        else:
            code = "{z}"
        tags.add("activation:" + activation)
        statements.append(f"h = {z}")
        statements += post_lines
        if code != "{z}":
            if layer.inline and not post_lines:
                statements[-1] = f"h = {code.format(z=z)}"
            else:
                statements.append(f"h = {code.format(z='h')}")
        statements += m.after.get(k, [])
        lines += ["        " + s for s in statements]
    lines.append(f"        return {m.returned.format(z='h')}")
    jit_apply = spec.jit_apply if m.jit_apply is None else m.jit_apply
    if jit_apply:
        tags.add("jit:apply")
        lines += ["", "    apply = jax.jit(apply)"]
    if spec.jit_init:
        tags.add("jit:init")
        lines += ["    init = jax.jit(init)"]
    lines += ["    return init, apply", ""]

    tags.add("structure:" + spec.structure)
    tags.add("keys:" + spec.keys)
    tags.add("optimizer:" + spec.optimizer)
    tags.add("mode:" + spec.mode)
    tags.add(f"depth:{depth}")

    def rate_code(r):
        return rng.choice({0: ("ETA",), 2: ("ETA * n",), -2: ("ETA / n",), 1: ("ETA * jnp.sqrt(n)",),
                           -1: ("ETA / jnp.sqrt(n)",)}.get(r, ()) + (f"ETA * n ** {r / 2}",))

    lines += ["", f"ETA = {spec.eta}", "", "",
              "def learning_rates(n):",
              '    """The learning rate of each weight in the training loop."""',
              f"    return {tree([rate_code(l.rate) for l in layers])}", "", "",
              "def sgd_update(n, params, x, y):",
              '    """One step of the training loop: the gradient and the update of each weight."""',
              "    _, apply = family(n)",
              "    grads = jax.grad(lambda p: 0.5 * jnp.sum((apply(p, x) - y) ** 2))(params)",
              "    return grads, jax.tree.map(lambda g, lr: -lr * g, grads, learning_rates(n))",
              "", ""]

    def weight_code(layer):
        return f"Weight({RATE_ARGUMENT}={layer.rate})"  # the rest is read from the code

    entries = []
    for layer in layers:
        path = declared_path(layer.path)
        code = m.declaration.get(path, weight_code(layer))
        if code is not None:
            entries.append(f'"{path}": {code}')
    if m.extra_weight:
        entries.append(f'"extra": Weight({RATE_ARGUMENT}=0)')
    if m.extra_leaf:
        entries.append(f'"unused": Weight({RATE_ARGUMENT}=0)')
    rng.shuffle(entries)
    if spec.optimizer == "tableau":
        a, b = spec.tableau
        rows = ", ".join("(" + "".join(number(rng, q) + ", " for q in row) + ")" for row in a)
        optimizer = f"RungeKutta(({rows},), ({', '.join(number(rng, q) for q in b)},))"
    else:
        optimizer = spec.optimizer
    x, y = spec.sample if m.sample is None else m.sample
    sample = [", ".join(number(rng, q) if isinstance(q, Fraction) else q for q in v) for v in (x, y)]
    rate = number(rng, spec.rate) if m.rate is None else m.rate
    lines += ["HYPERPARAMETERS = Hyperparameters(",
              "    {" + ",\n     ".join(entries) + "},",
              f"    learning_rate={rate}, input=[{sample[0]}], target=[{sample[1]}],",
              f"    optimizer={optimizer if m.optimizer is None else m.optimizer})", ""]
    return "\n".join(lines)


def execute(source, label):
    namespace = {}
    exec(compile(source, f"<generated {label}>", "exec"), namespace)
    return namespace


# ---------------------------------------------------------------------------------------
# Oracles. None of them calls the converter.

def expected_manifest(spec, conventions):
    """The manifest the generated code should produce. Values of the conventions come from
    Lean (`scaling-certify --conventions`); the keys are literals (see LAYER_KEYS)."""
    width = conventions["width"]
    dim = lambda d: width if d == "n" else d
    text = lambda qs: [str(Fraction(q)) for q in qs]
    if spec.optimizer == "tableau":
        a, b = spec.tableau
        optimizer = {"method": conventions["method"], "a": [text(row) for row in a], "b": text(b)}
    else:
        name = {"SGD": "euler", "HEUN": "heun", "RK4": "rk4"}[spec.optimizer]
        optimizer = conventions["tableaus"][name]
    layers = [dict(zip(LAYER_KEYS, (dim(l.fan_in), dim(l.fan_out), l.activation, l.forward,
                                    l.init_std, l.rate))) for l in spec.layers]
    return {"schema": conventions["schema"], "initialization": conventions["initialization"],
            "loss": conventions["loss"], "layers": layers, "optimizer": optimizer,
            "learning_rate": str(spec.rate),
            "repeated_sample": {"input": text(spec.sample[0]), "target": text(spec.sample[1])}}


def get(params, path):
    for component in path:
        params = params[component]
    return params


def matrices(spec, params):
    """The weights in evaluation order, as (output, input) matrices, from the generator's
    record of where each weight is stored and how the code multiplies it."""
    return [np.asarray(get(params, l.path)).T if l.stored == "io" else np.asarray(get(params, l.path))
            for l in spec.layers]


def root_power(n, exponent):
    """n^(exponent/2) from exact integer powers and one correctly rounded square root."""
    whole, half = divmod(exponent, 2)
    return float(Fraction(n) ** whole) * (math.sqrt(n) if half else 1.0)


def run_ir(manifest, weights, n, x, *, multipliers=True, absolute=False):
    """Evaluate the IR: each layer multiplies its matrix product by √n^forward and applies
    its activation. `absolute` evaluates |W| |h| with the same multipliers, which bounds
    rounding errors, and `multipliers=False` drops the multipliers."""
    h = np.abs(x) if absolute else np.asarray(x, dtype=np.float64)
    for layer, w in zip(manifest["layers"], weights, strict=True):
        rows, cols = (n if d == "n" else d for d in (layer["output"], layer["input"]))
        if w.shape != (rows, cols):
            raise AssertionError(f"layer {layer} at width {n} has a {w.shape} matrix")
        c = root_power(n, layer["forward"]) if multipliers else 1.0
        h = c * ((np.abs(w) if absolute else w) @ h)
        if layer["activation"] == "relu" and not absolute:
            h = np.maximum(h, 0)
        elif layer["activation"] not in ("identity", "relu"):
            raise AssertionError(f"unknown activation {layer['activation']}")
    return h


def rounding(manifest, n):
    """First-order relative bound on rounding in one evaluation of the chain (Higham,
    Accuracy and Stability of Numerical Algorithms, 2nd ed., §3.5): a computed product
    W h of fan-in m errs by at most γ_m |W||h|; ReLU is 1-Lipschitz; later layers carry an
    error forward through |W|. Each layer adds its fan-in plus 32 roundings, which covers
    the multipliers (at most a few correctly rounded operations each)."""
    return UNIT * sum((n if l["input"] == "n" else l["input"]) + 32 for l in manifest["layers"])


def slope_weights(widths):
    """Least-squares slope of y against log width is Σ w_i y_i with these w_i (Σ w_i = 0)."""
    x = np.log(np.asarray(widths, dtype=np.float64))
    centered = x - x.mean()
    return centered / np.sum(centered ** 2)


def log_deviation(entries, false_alarm):
    """δ with P(|log mean square| > δ) ≤ false_alarm for `entries` standard normals. The
    Chernoff bounds give exp(-N g(±δ) / 2) for g(δ) = e^δ - 1 - δ and g(-δ) = e^-δ - 1 + δ;
    the lower tail is the larger, so solving it with half the probability covers both."""
    target = 2 * math.log(2 / false_alarm) / entries
    low, high = 0.0, 50.0
    for _ in range(200):
        mid = (low + high) / 2
        low, high = (mid, high) if math.exp(-mid) - 1 + mid < target else (low, mid)
    return high


# ---------------------------------------------------------------------------------------
# Part d: edits that leave the language. Each takes the spec and a random generator and
# returns a Mutation, or None when it does not apply to this network.

UNSUPPORTED = r"unsupported (JAX|random) operation"
RELU = r"ReLU, written jax\.nn\.relu\(h\) or jnp\.maximum\(h, 0\)"
SYMBOLIC = r"symbolic width n.*range\(n\)"
branch = lambda asked: rf"the network branches on the width: {asked} at <generated [^>]*>:\d+, in "
BRANCH = branch(".*")
DRAW = r"jax\.random\.normal\(key, shape"


def hidden(spec):
    return [k for k in range(len(spec.layers) - 1)]


def m_activation(spec, rng):
    k = rng.choice(hidden(spec))
    code = rng.choice(("jnp.tanh({z})", "jax.nn.sigmoid({z})", "jax.nn.gelu({z})",
                       "jax.nn.silu({z})", "jax.nn.softplus({z})", "jax.nn.leaky_relu({z})",
                       "jax.nn.elu({z})", "jax.nn.relu6({z})", "jnp.abs({z})", "jnp.square({z})",
                       "jnp.sin({z})", "jnp.where({z} > 0, {z}, 0.0)", "{z} * ({z} > 0)"))
    # The ReLU look-alikes do not map directly: their rejection names the two that do.
    expect = UNSUPPORTED + (".*" + RELU if "> 0" in code else "")
    return Mutation("unsupported activation " + code, expect, activation={k: code})


def m_data_dependence(spec, rng):
    k = rng.choice(hidden(spec))
    line = rng.choice(("h = h * jnp.sum(x ** 2)", "h = h / jnp.linalg.norm(x)",
                       "h = h * (x[0] > 0)", "h = h / jnp.sqrt(jnp.mean(h ** 2))",
                       "h = h * jax.random.bernoulli(jax.random.key(0), 0.5, h.shape)",
                       "h = jax.lax.stop_gradient(h)", "h = h * jnp.mean(x)",
                       "h = jax.lax.fori_loop(0, 2, lambda i, u: 1.0 * u, h)",
                       "h = jax.checkpoint(lambda u: 1.0 * u)(h)",
                       "h = jax.lax.cond(n > 0, lambda u: u, lambda u: 2.0 * u, h)",
                       "h = jax.lax.cond(n % 2, lambda u: u, lambda u: 2.0 * u, h)"))
    # n > 0 is a comparison in Python, before cond sees a predicate.
    expect = branch("n > 0") if "n > 0" in line else UNSUPPORTED
    return Mutation("data dependence or control flow: " + line, expect, after={k: [line]})


def m_bias_or_skip(spec, rng):
    k = rng.choice(hidden(spec))
    options = ["h = h + 0.1", "h = h + jnp.ones(h.shape[0])"]
    if 0 < k and spec.layers[k].fan_in == "n":
        options.append("h = h + h")
    line = rng.choice(options)
    return Mutation("bias or skip: " + line, r"unsupported JAX operation 'add'.*Biases and skip",
                    after={k: [line]})


def m_width(spec, rng):
    k = rng.choice(hidden(spec))
    code = rng.choice(("2 * n", "n + 1", "n // 2", "n * n // 16"))
    return Mutation("hidden size " + code, "hidden size must be exactly n", size={k: code})


def m_fixed_hidden(spec, rng):
    k = rng.choice(hidden(spec))
    # Python accepts fixed sizes anywhere; Lean requires width n between input and output.
    # A multiplier from h.shape[0] is then a constant, and can be reported first.
    return Mutation("fixed hidden size", r"rejected manifest: the layers must form a chain"
                    r"|multiplies weight|is not rational",
                    size={k: str(rng.choice((4, 8, 12)))})


def m_init(spec, rng):
    k = rng.randrange(len(spec.layers))
    std = std_code(rng, spec.layers[k].init_std) if spec.layers[k].init_std else "1.0"
    options = [
        (f"{std} * 3 ** 0.5 * jax.random.uniform({{key}}, {{shape}}, minval=-1.0, maxval=1.0)",
         DRAW),
        (f"{std} * jax.random.truncated_normal({{key}}, -1.5, 1.5, {{shape}}) / 0.7", DRAW),
        (f"jax.nn.initializers.normal(stddev={std})({{key}}, {{shape}})", DRAW),
        ('jax.nn.initializers.variance_scaling(1.0, "fan_in", "normal")({key}, {shape})', DRAW),
        (f"2.0 * {std} * jax.random.normal({{key}}, {{shape}})", "starts with standard deviation 2"),
        (f"jnp.sqrt(jnp.sqrt(n)) * {std} * jax.random.normal({{key}}, {{shape}})",
         "a power of n must be a multiple of 1/2"),
        (f"{std} * jax.random.normal(jax.random.key(0), {{shape}})", "random_seed"),
        (f"{std} * (1.0 + jax.random.normal({{key}}, {{shape}}))",
         "unsupported JAX operation 'add'. A weight must be one draw"),
        (f"{std} * jax.random.normal({{key}}, {{shape}}, jnp.bfloat16).astype(jnp.float32)",
         "dtype float32 or float64 .*not dtype=bfloat16"),
        (f"{std} * jax.random.normal({{key}}, {{shape}}) * (1 / n if n % 128 else 1 / n) * n",
         branch(r"bool\(mod\(n, 128\)\)")),
    ]
    code, expect = rng.choice(options)
    return Mutation("initialization " + code, expect, init={k: code})


def square(spec):
    """The layers with an n × n weight."""
    return [k for k, l in enumerate(spec.layers) if l.fan_in == "n" and l.fan_out == "n"]


def m_shared_key(spec, rng):
    """Two weights drawn from one key. Any two weights: the reader compares keys, not draws."""
    i, j = rng.sample(range(len(spec.layers)), 2)
    other = {"split": f"keys[{i}]", "unpack": f"k{i}", "chain": f"k{i}"}
    return Mutation("shared key", "is used twice", key={j: other[spec.keys]})


def m_key(spec, rng):
    k = rng.randrange(len(spec.layers))
    code, expect = rng.choice(((f"jax.random.fold_in(key, {k})", "random_fold_in"),
                               ("jax.random.key(0)", "random_seed"),
                               ("jax.random.PRNGKey(0)", "random_seed")))
    return Mutation("key " + code, "unsupported random operation '" + expect, key={k: code})


def m_forward(spec, rng):
    k = rng.randrange(len(spec.layers))
    code, expect = rng.choice((("jnp.sqrt(jnp.sqrt(n))", "a power of n must be a multiple of 1/2"),
                               ("2.0", "multiplies weight .* by 2"),
                               ("jnp.sqrt(2.0)", "the square root of 2 is not rational"),
                               ("math.log(n)", branch(r"float\(n\)")), ("-1.0", "positive"),
                               ("0.0", "positive"),
                               ("(jnp.sqrt(jnp.asarray(n) ** 3) / (n * jnp.sqrt(n)))",
                                "integer arithmetic on the width: integer_pow gives int"),
                               ("(jnp.asarray(n).astype(jnp.int8) / n)",
                                "integer arithmetic on the width: convert_element_type gives int8"),
                               ("(2.0 if n == 128 else 1.0)", branch("n == 128"))))
    return Mutation("multiplier " + code, expect, factor={k: code})


def m_power(spec, rng):
    """Python powers of the symbolic width that JAX refuses."""
    k = rng.randrange(len(spec.layers))
    code = rng.choice(("n ** 0.5 / jnp.sqrt(n)", "n ** -1 * n", "n ** 1.0 / n"))
    return Mutation("power " + code, r"Write jnp\.sqrt\(n\)", factor={k: code})


def m_concrete_width(spec, rng):
    k = rng.choice(hidden(spec))
    line = rng.choice(("for _ in range(n): pass", "h = h * int(n) / n",
                       "h = jnp.maximum(h, 0) if n > 100 else h", "h = h * float(n) / n",
                       "h = h if n % 128 else -h", "h = h if n // 1024 else 2.0 * h",
                       "assert n > 0", "h = h if n != 128 else 2.0 * h",
                       "h = h * max(n, 1) / n"))
    return Mutation("code that decides on n in Python: " + line, BRANCH, after={k: [line]})


def m_inexact(spec, rng):
    choice = rng.randrange(6)
    if choice == 0:
        return Mutation("float rate", "not exact", rate=repr(float(spec.rate)))
    if choice == 1:
        return Mutation("bool rate", "not exact", rate="True")
    if choice == 2:
        x, y = spec.sample
        return Mutation("float sample", "not exact", sample=(("0.5",) + tuple(x[1:]), y))
    if choice == 3:
        x, y = spec.sample
        return Mutation("numpy sample", "not exact", sample=(x, ("np.float64(1)",) + tuple(y[1:])))
    if choice == 4:
        path = declared_path(spec.layers[0].path)
        return Mutation("float exponent", "width exponents must be integers",
                        declaration={path: f"Weight({RATE_ARGUMENT}={spec.layers[0].rate}.0)"})
    return Mutation("float tableau", "not exact", optimizer="RungeKutta(((), (0.5,)), (0, 1))")


def m_declaration(spec, rng):
    path = declared_path(spec.layers[rng.randrange(len(spec.layers))].path)
    if rng.random() < 0.5:
        return Mutation("missing declaration", "the declaration names the weights",
                        declaration={path: None})
    return Mutation("extra declaration", "the declaration names the weights", extra_weight=True)


def m_structure(spec, rng):
    last = len(spec.layers) - 1
    k = rng.choice(hidden(spec))
    after = spec.layers[k + 1]
    a = access(after.path)
    # (Aᵀ A) h or (A Aᵀ) h with the next weight A: a product of two weights, then the vector.
    gram = f"({a}.T @ {a})" if after.stored == "oi" else f"({a} @ {a}.T)"
    return rng.choice([
        Mutation("unused weight", "does not depend on the weights", extra_leaf=True),
        Mutation("sum of the output", "unsupported JAX operation 'reduce_sum'",
                 returned="jnp.sum({z}) * jnp.ones(1)"),
        Mutation("scaled after a final ReLU", "the output of a linear last layer",
                 activation={last: "jax.nn.relu({z})"}, returned="{z} * 2.0"),
        Mutation("product of two weights", "a product must multiply one weight matrix",
                 after={k: [f"h = {gram} @ h"]}),
    ])


def m_output_container(spec, rng):
    return rng.choice(output_containers(spec))


def output_containers(spec):
    return [Mutation("tuple output", "must return one vector", returned="({z},)"),
            Mutation("list output", "must return one vector", returned="[{z}]"),
            Mutation("dict output", "must return one vector", returned='{{"y": {z}}}')]


def m_sample_size(spec, rng):
    return rng.choice(wrong_samples(spec))


def wrong_samples(spec):
    """Samples one entry too long or too short, which may leave them empty."""
    x, y = spec.sample
    wrong = lambda what, k, network, e: (f"the sample {what} has size {k}, but the network "
                                         f"{network} of size {e}$")
    takes, returns = "takes an input", "returns an output"
    return [Mutation("longer input", wrong("input", len(x) + 1, takes, len(x)),
                     sample=(x + (Fraction(1),), y)),
            Mutation("shorter input", wrong("input", len(x) - 1, takes, len(x)), sample=(x[:-1], y)),
            Mutation("longer target", wrong("target", len(y) + 1, returns, len(y)),
                     sample=(x, y + (Fraction(1),))),
            Mutation("shorter target", wrong("target", len(y) - 1, returns, len(y)),
                     sample=(x, y[:-1]))]


def m_tied(spec, rng):
    """One n × n weight used in two layers."""
    if len(square(spec)) < 2:
        return None
    i, j = rng.sample(square(spec), 2)
    return Mutation("tied weights", "used twice", weight={j: i})


def m_last_relu(spec, rng):
    return Mutation("ReLU on the last layer", "the output of a linear last layer",
                    activation={len(spec.layers) - 1: "jax.nn.relu({z})"})


def m_container(spec, rng):
    """A pytree node other than dict, list and tuple, whose unflatten could change a leaf."""
    code, unwrap, name = rng.choice((
        ("jax.tree_util.Partial(lambda p: p, {params})", "params.args[0]", "Partial"),
        ("collections.OrderedDict(value={params})", 'params["value"]', "OrderedDict"),
        ("[{params}, None]", "params[0]", "NoneType")))
    return Mutation("parameters in a " + name, f"init returns a {name} at params",
                    container=code, unwrap=unwrap)


def m_lean_only(spec, rng):
    choice = rng.randrange(3)
    if choice == 0:
        return Mutation("zero rate", "rejected manifest: the learning rate must be positive", rate="0")
    if choice == 1:
        return Mutation("negative rate", "rejected manifest: the learning rate must be positive",
                        rate='"-1/10"')
    return Mutation("malformed tableau", "rejected manifest: the optimizer must be an explicit "
                    "Runge-Kutta tableau", optimizer="RungeKutta(((), (1, 1)), (0, 1))")


MUTATIONS = (m_activation, m_data_dependence, m_bias_or_skip, m_width, m_fixed_hidden, m_init,
             m_shared_key, m_tied, m_forward, m_inexact, m_declaration, m_structure, m_last_relu,
             m_lean_only, m_key, m_power, m_concrete_width, m_output_container, m_sample_size,
             m_container)
PAIRED = (m_shared_key, m_tied)  # m_tied needs two n × n weights; such cases get one of these


def outcome(source, label, folder):
    """Where a case is rejected and why: ("declaration" | "adapt" | "lean", message), or
    ("accepted", manifest), or ("crash", message) for any other exception."""
    try:
        namespace = execute(source, label)
    except ValueError as e:
        return "declaration", str(e)
    except Exception as e:  # noqa: BLE001 - reported as a failure, with its type
        return "crash", f"{type(e).__name__} while running the source: {e}"
    try:
        setup = adapt(namespace["family"], namespace["HYPERPARAMETERS"])
    except ValueError as e:
        return "adapt", str(e)
    except Exception as e:  # noqa: BLE001 - reported as a failure, with its type
        return "crash", f"{type(e).__name__}: {e}"
    path = Path(folder) / "mutated.json"
    path.write_text(setup.to_json())
    done = run_certifier(path, Path(folder) / "mutated.report.json")
    if done.returncode == 2:
        return "lean", done.stderr
    return "accepted", setup.to_json()


# ---------------------------------------------------------------------------------------

@dataclass
class Case:
    index: int
    spec: Spec
    source: str
    namespace: dict = None
    setup: object = None
    error: str = None

    @property
    def label(self):
        return f"seed={SEED} case={self.index}"

    def explain(self, what):
        return (f"{what}\nReproduce: SCALING_CONVERTER_SEED={SEED}, case {self.index} "
                f"(generate({SEED}, {self.index})). Source:\n{self.source}")


class ConverterGrammarTests(unittest.TestCase):
    """Generated networks against independent oracles. The first failure of each case is
    reported with its seed and source."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "scripts"))
        import verify_fc
        cls.fc = verify_fc
        run = subprocess.run(["lake", "exe", "scaling-certify", "--conventions"], cwd=ROOT,
                             check=True, capture_output=True, text=True)
        cls.conventions = json.loads(run.stdout)
        cls.cases = []
        for i in range(CASES):
            spec = generate(SEED, i)
            source = render(spec)
            case = Case(i, spec, source)
            try:
                case.namespace = execute(source, case.label)
                case.setup = adapt(case.namespace["family"], case.namespace["HYPERPARAMETERS"])
            except Exception as e:  # noqa: BLE001 - every test of this case reports it
                case.error = f"{type(e).__name__}: {e}"
            cls.cases.append(case)

    def check_each(self, check):
        """Run `check(case)` in a subtest per case, so that a failure names its case and the
        other cases still run. Cases that adapt rejected are reported by
        test_adapt_accepts_every_generated_network."""
        for case in self.cases:
            with self.subTest(case=case.label):
                if case.error is None:
                    check(case)

    def test_key_table(self):
        """The literal keys above are the fields of the front end's layer record."""
        self.assertEqual(set(LAYER_KEYS), {f.name for f in fields(Layer)})

    def test_adapt_accepts_every_generated_network(self):
        for case in self.cases:
            with self.subTest(case=case.label):
                self.assertIsNone(case.error, case.explain(f"adapt rejected: {case.error}"))

    def test_manifest_matches_the_code(self):
        """Sizes, order, activations, exponents and declaration, exactly."""
        def check(case):
            expected = expected_manifest(case.spec, self.conventions)
            self.assertEqual(json.loads(case.setup.to_json()), expected,
                             case.explain("the manifest differs from the generated code"))
        self.check_each(check)

    def test_the_ir_computes_the_same_function(self):
        """At widths adapt never traced, on random weights and inputs."""
        def check(case):
            manifest = json.loads(case.setup.to_json())
            rng = np.random.default_rng(case.index)
            for n in FUNCTION_WIDTHS:
                init, apply = case.namespace["family"](n)
                params = init(jax.random.key(1000 + n))
                weights = matrices(case.spec, params)
                bound = 4 * rounding(manifest, n)  # two evaluations, and second-order terms
                for _ in range(3):
                    x = rng.normal(size=case.spec.d_in)
                    actual = np.asarray(apply(params, jnp.asarray(x)))
                    expected = run_ir(manifest, weights, n, x)
                    size = run_ir(manifest, weights, n, x, absolute=True)
                    self.assertEqual(actual.shape, expected.shape, case.explain("output shape"))
                    excess = np.abs(actual - expected) - bound * size
                    self.assertTrue(np.all(excess <= 0), case.explain(
                        f"at width {n} the JAX output {actual} differs from the IR's {expected} "
                        f"by more than {bound:.3g} times {size}"))
        self.check_each(check)

    def test_initialization_exponents(self):
        """The log mean square of each weight's initial entries against log width has slope
        init_std."""
        w = slope_weights(INIT_WIDTHS)

        def check(case):
            manifest = json.loads(case.setup.to_json())
            squares = np.zeros((len(case.spec.layers), len(INIT_WIDTHS)))
            counts = np.zeros_like(squares)
            for j, n in enumerate(INIT_WIDTHS):
                init, _ = case.namespace["family"](n)
                shapes = jax.eval_shape(init, jax.random.key(0))
                smallest = min(math.prod(get(shapes, l.path).shape) for l in case.spec.layers)
                keys = jax.random.split(jax.random.key(2000 + case.index),
                                        -(-INIT_ENTRIES // smallest))
                draws = jax.jit(jax.vmap(init))(keys)
                for k, layer in enumerate(case.spec.layers):
                    entries = np.asarray(get(draws, layer.path), dtype=np.float64)
                    squares[k, j], counts[k, j] = np.mean(entries ** 2), entries.size
            for k, layer in enumerate(manifest["layers"]):
                measured = float(w @ np.log(squares[k]))
                # Each width's log mean square lies within δ_i of its expectation, except with
                # probability FALSE_ALARM / widths; the slope then lies within Σ |w_i| δ_i.
                tolerance = sum(abs(wi) * log_deviation(c, FALSE_ALARM / len(INIT_WIDTHS))
                                for wi, c in zip(w, counts[k]))
                self.assertLess(tolerance, 0.5, case.explain("too few entries to resolve one unit"))
                self.assertLessEqual(abs(measured - layer["init_std"]), tolerance, case.explain(
                    f"layer {k}: init_std {layer['init_std']}, measured slope {measured:.4f} "
                    f"± {tolerance:.4f} from mean squares {squares[k]}"))
        self.check_each(check)

    def test_forward_exponents(self):
        """The output over the plain chain (no multipliers) has slope Σ forward / 2. For
        identity and ReLU layers only the sum is a property of the function: a positive factor
        commutes with both, so where it is credited is the convention that
        test_manifest_matches_the_code checks."""
        w = slope_weights(FORWARD_WIDTHS)

        def check(case):
            manifest = json.loads(case.setup.to_json())
            rng = np.random.default_rng(10_000 + case.index)
            logs, errors = [], []
            for n in FORWARD_WIDTHS:
                init, apply = case.namespace["family"](n)
                best = None
                # A ReLU chain can be dead on one draw and input: try a few of each.
                for draw in range(4):
                    params = init(jax.random.key(3000 + 10 * n + draw))
                    weights = matrices(case.spec, params)
                    for _ in range(4):
                        x = rng.normal(size=case.spec.d_in)
                        plain = run_ir(manifest, weights, n, x, multipliers=False)
                        if not np.any(plain):
                            continue
                        size = run_ir(manifest, weights, n, x, multipliers=False, absolute=True)
                        # y = M ỹ: with rounding e ≤ γ M |W|..|x| in both evaluations,
                        # |M̂ / M - 1| ≤ 2γ ‖size‖ / ‖ỹ‖ by Cauchy-Schwarz; doubled for safety.
                        rho = 4 * rounding(manifest, n) * np.linalg.norm(size) / np.linalg.norm(plain)
                        if best is None or rho < best[1]:
                            actual = np.asarray(apply(params, jnp.asarray(x)), dtype=np.float64)
                            best = (float(actual @ plain / (plain @ plain)), rho)
                self.assertIsNotNone(best, case.explain(f"every unit is dead at width {n}"))
                self.assertGreater(best[0], 0, case.explain("a nonpositive overall multiplier"))
                logs.append(math.log(best[0]))
                errors.append(best[1] / (1 - best[1]))
            measured = 2 * float(w @ np.array(logs))
            tolerance = 2 * float(np.abs(w) @ np.array(errors))
            self.assertLess(tolerance, 0.5, case.explain("rounding too large to resolve one unit"))
            total = sum(layer["forward"] for layer in manifest["layers"])
            self.assertLessEqual(abs(measured - total), tolerance, case.explain(
                f"total forward exponent {total}, measured {measured:.6f} ± {tolerance:.2g}"))
        self.check_each(check)

    def test_rate_exponents(self):
        """One update of the user's training loop over the gradient, against log width, has
        slope rate / 2 for each weight and intercept the log of the base rate."""
        w = slope_weights(RATE_WIDTHS)
        x_mean = float(np.mean(np.log(RATE_WIDTHS)))

        def check(case):
            manifest = json.loads(case.setup.to_json())
            rng = np.random.default_rng(20_000 + case.index)
            ratios = np.zeros((len(case.spec.layers), len(RATE_WIDTHS)))
            errors = np.zeros_like(ratios)
            for j, n in enumerate(RATE_WIDTHS):
                init, _ = case.namespace["family"](n)
                params = init(jax.random.key(4000 + n))
                x, y = rng.normal(size=case.spec.d_in), rng.normal(size=case.spec.d_out)
                grads, updates = case.namespace["sgd_update"](n, params, jnp.asarray(x),
                                                              jnp.asarray(y))
                for k, layer in enumerate(case.spec.layers):
                    g = np.asarray(get(grads, layer.path)).ravel()
                    u = np.asarray(get(updates, layer.path)).ravel()
                    self.assertTrue(np.any(g), case.explain(f"zero gradient in layer {k}"))
                    ratios[k, j] = -(u @ g) / (g @ g)
                    # u = fl(-lr g) entrywise, so the sums share sign and each errs by at most
                    # γ_N relative; lr itself is a few correctly rounded operations.
                    errors[k, j] = (2 * g.size + 16) * UNIT
            for k, layer in enumerate(manifest["layers"]):
                logs = np.log(ratios[k])
                measured = 2 * float(w @ logs)
                tolerance = 2 * float(np.abs(w) @ (errors[k] / (1 - errors[k])))
                self.assertLess(tolerance, 0.5)
                self.assertLessEqual(abs(measured - layer[RATE_KEY]), tolerance, case.explain(
                    f"layer {k}: rate exponent {layer[RATE_KEY]}, measured {measured:.6f}"))
                # The intercept of the line with the exact slope: the mean of the logs errs by
                # at most the largest per-width error, and ETA by one rounding.
                base = float(np.mean(logs)) - layer[RATE_KEY] / 2 * x_mean
                exact = math.log(Fraction(manifest["learning_rate"]))
                self.assertLessEqual(abs(base - exact), float(np.max(errors[k])) * 2 + 4 * UNIT,
                                     case.explain(f"layer {k}: base rate {math.exp(base)}"))
        self.check_each(check)

    def test_lean_reads_the_manifest(self):
        """Lean accepts every manifest, echoes it, proves its claims, and every
        REPLAY_EVERY-th certificate replays standalone with the audited declarations."""
        def check(case):
            with tempfile.TemporaryDirectory() as folder:
                folder = Path(folder)
                manifest = folder / "manifest.json"
                manifest.write_text(case.setup.to_json())
                replay = case.index % REPLAY_EVERY == 0
                certificate = folder / "certificate.lean"
                try:
                    report = certify_file(manifest, folder / "report.json",
                                          certificate if replay else None)
                except ValueError as e:
                    self.fail(case.explain(f"Lean did not accept the manifest: {e}"))
                self.assertEqual(report["manifest"], expected_manifest(case.spec, self.conventions),
                                 case.explain("Lean echoed a different manifest"))
                self.assertEqual(report["errors"], [], case.explain("Lean reported errors"))
                self.assertIs(report["checked"], True)
                if replay:
                    output = self.fc.run("lake", "env", "lean", str(certificate))
                    self.fc.audit_certificate(report, certificate, output)
        self.check_each(check)

    def test_outside_the_language_is_rejected(self):
        """Each case gets two edits that leave the language; each must be rejected with its
        reason, by the declaration, by adapt or by Lean."""
        seen = set()

        def check(case):
            rng = random.Random(f"{SEED}:{case.index}:mutate")
            second = (PAIRED[case.index % 2] if len(square(case.spec)) >= 2
                      else rng.choice(MUTATIONS))
            for kind in (MUTATIONS[case.index % len(MUTATIONS)], second):
                mutation = kind(case.spec, rng)
                if mutation is None:
                    continue
                seen.add(kind.__name__)
                source = render(case.spec, mutation)
                with self.subTest(mutation=mutation.name):
                    stage, message = outcome(source, case.label + " mutated", folder)
                    what = case.explain(
                        f"mutation {mutation.name!r} was {stage}: {message[:2000]}\n"
                        f"expected a rejection matching {mutation.expect!r}"
                    ).replace(case.source, source)
                    self.assertIn(stage, ("declaration", "adapt", "lean"), what)
                    self.assertRegex(message, re.compile(mutation.expect, re.S), what)

        with tempfile.TemporaryDirectory() as folder:
            self.check_each(check)
        if CASES >= len(MUTATIONS):
            missing = {m.__name__ for m in MUTATIONS} - seen
            if not any(len(square(case.spec)) >= 2 for case in self.cases):
                missing -= {m.__name__ for m in PAIRED}
            self.assertFalse(missing, f"mutations never applied: {missing}")

    def test_generator_covers_the_language(self):
        """At the default size the cases use every construct the generator knows."""
        if CASES < 30:
            self.skipTest("coverage is asserted for runs of at least 30 cases")
        tags = set().union(*(case.spec.tags for case in self.cases))
        wanted = ({"structure:" + s for s in STRUCTURES} | {"mode:" + m for m in MODES}
                  | {"optimizer:" + o for o in OPTIMIZERS} | {"keys:" + k for k in KEYS}
                  | {"init:" + i for i in INITS} | {"relu:" + r for r in RELUS}
                  | {f"product:{o}:{p}" for o, ps in PRODUCTS.items() for p in ps}
                  | {"slot:matrix", "slot:post", "slot:before-input", "slot:before-relu",
                     "slot:before-identity", "factor:left", "factor:right", "factor:divide",
                     "factor:constant", "factor:shape", "jit:apply", "jit:init",
                     "activation:relu", "activation:identity"}
                  | {f"depth:{d}" for d in (2, 3, 4, 5)})
        self.assertFalse(wanted - tags, f"constructs never generated: {sorted(wanted - tags)}")

    def rejected_by_adapt(self, edits):
        """Each edit of the first few cases must be a ValueError of adapt matching it."""
        with tempfile.TemporaryDirectory() as folder:
            for case in [c for c in self.cases if c.error is None][:3]:
                for mutation in edits(case.spec):
                    with self.subTest(case=case.label, mutation=mutation.name):
                        stage, message = outcome(render(case.spec, mutation), case.label, folder)
                        self.assertEqual(stage, "adapt", message)
                        self.assertRegex(message, mutation.expect)

    def test_output_containers_are_rejected_with_a_reason(self):
        """A vector returned inside a one-element tuple, list or dict is flattened by the trace
        to one output; adapt must still reject it with its ValueError."""
        self.rejected_by_adapt(output_containers)

    def test_samples_of_the_wrong_size_are_rejected_with_a_reason(self):
        """A declared input or target of the wrong length is a ValueError naming the sample, its
        size and the network's, not an error inside JAX."""
        self.rejected_by_adapt(wrong_samples)

if __name__ == "__main__":
    unittest.main()
