from collections import OrderedDict, namedtuple
import copy
from dataclasses import dataclass
import json
import math
import random
import re
import sys
import tempfile
import unittest
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
from jax.random import normal as prebound_normal  # bound before adapt replaces jax.random.normal
import numpy as np

from scaling_frontend import (HEUN, RK4, SGD, Hyperparameters, RungeKutta, Weight, adapt, certify,
                              train_step)
from scaling_frontend.certify import certify_file, run_certifier
from scaling_frontend.protocol import parse_json, reported_factor
from shipped_examples import CERTIFICATES, EXAMPLES, REPORTS

jax.config.update("jax_enable_x64", True)
deep_relu, maximal_update, neural_tangent, relu = (
    EXAMPLES[name][0] for name in ("deep_relu", "maximal_update", "neural_tangent", "relu"))


def normal(key, *shape):
    return jax.random.normal(key, shape)


def single(apply, *shape):
    """A family with the one weight `w`, for functions outside the language."""
    return lambda n: (lambda key: {"w": normal(jax.random.split(key)[0],
                                               *(n if d == "n" else d for d in shape))}, apply)


def drawn(draw):
    """The maximal update network with its weights drawn by `draw(n, hidden_key, readout_key)`."""
    def family(n):
        def init(key):
            hidden, readout = draw(n, *jax.random.split(key))
            return {"hidden": hidden, "readout": readout}
        return init, maximal_update(n)[1]
    return family


def applied(apply):
    """The maximal update network with the forward function `apply(n, params, x)`."""
    return lambda n: (maximal_update(n)[0], lambda p, x: apply(n, p, x))


def exponents(setup):
    return [(l.input, l.output, l.activation, l.forward, l.init_std, l.rate_exponent)
            for l in setup.layers]


def evaluate(setup, params, n, x):
    """Apply effective matrices in layer order, independently of JAX's pytree ordering."""
    for layer, w in zip(setup.layers, params, strict=True):
        x = n ** (layer.forward / 2) * (w @ x)
        x = np.maximum(x, 0) if layer.activation == "relu" else x
    return x


def verdicts(report):
    return {v["constraint"]: (v["verdict"], v["status"]) for v in report["verdicts"]}


def residual_factor(report):
    """Read the factor only when Lean has proved a fixed residual factor on this sample."""
    claim, = (v for v in report["verdicts"] if v["constraint"] == "residual_factor")
    assert claim["verdict"] == "holds"
    return reported_factor(claim)


def rescaled_ntp(power, h):
    """Store both matrices at n⁻ᵖ and undo that scale before either product."""
    def family(n):
        """Use the same normal draws as the ordinary neural tangent step."""
        init, _ = neural_tangent(n)

        def draw(key):
            """Change only the storage coordinates."""
            return jax.tree.map(lambda w: w * n ** float(-power), init(key))

        def apply(p, x):
            """Avoid a tiny intermediate dot product in the user's computation."""
            hidden = (p["hidden"] * n ** float(power)) @ x
            return (p["readout"] * n ** (power - 0.5)) @ hidden

        return draw, apply

    weights = {k: Weight(rate_exponent=-4 * power) for k in h.weights}
    return family, replace(h, weights=weights)


def factor(setup):
    """Compute R(z) = 1 + z bᵀ(I − zA)⁻¹𝟙 by exact elimination for a frozen kernel.

    Each trainable matrix contributes its rate times the other matrix's squared scale,
    the squared forward factors and n units. Only terms of width exponent zero survive.
    """
    h = setup.hyperparameters
    a, b = setup.layers
    common = 2 * (1 + a.forward + b.forward)
    powers = (common + a.rate_exponent + 2 * b.init_std,
              common + b.rate_exponent + 2 * a.init_std)
    assert max(powers) <= 0
    z = -powers.count(0) * h.learning_rate * h.input[0] ** 2
    rows, weights = h.optimizer.a, h.optimizer.b
    # I − zA is unit lower triangular. Eliminate columns in the augmented matrix.
    matrix = [[-z * c for c in row] + [Fraction(1)] + [Fraction(0)] * (len(rows) - i - 1)
              + [Fraction(1)] for i, row in enumerate(rows)]
    for i, pivot in enumerate(matrix):
        for j in range(i + 1, len(matrix)):
            row = matrix[j]
            matrix[j] = [u - row[i] * v for u, v in zip(row, pivot)]
    return 1 + z * sum(w * row[-1] for w, row in zip(weights, matrix))


class AdaptorTests(unittest.TestCase):
    def assertRejected(self, cases, h=EXAMPLES["maximal_update"][1]):
        """Each family must be rejected by adapt with a ValueError matching its message."""
        for family, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                adapt(family, h)

    def test_required_declarations(self):
        """The rate exponent and the training method cannot be read from the network."""
        with self.assertRaisesRegex(TypeError, "rate_exponent"):
            Weight()
        with self.assertRaisesRegex(TypeError, "optimizer"):
            Hyperparameters({}, 1, [1], [1])

    def test_read_values_cannot_be_declared(self):
        """The standard deviation and the multiplier are read from the code, so a value is never
        given twice: the old keywords and the old positional init_std are refused."""
        for removed in ({"init_std": 0}, {"forward": 0}):
            with self.subTest(removed=removed), self.assertRaisesRegex(TypeError, "unexpected"):
                Weight(rate_exponent=0, **removed)
        with self.assertRaisesRegex(TypeError, "positional"):
            Weight(-2, rate_exponent=-2)

    def test_exponents_are_read_exactly(self):
        """Large and odd powers, in every accepted spelling, with no floating point involved."""
        def family(n):
            def init(key):
                a, b = jax.random.split(key)
                return {"hidden": normal(a, n, 1) * n ** 20,
                        "readout": jax.random.normal(b, (1, n), jnp.float32) / jnp.sqrt(n) ** 41}

            def apply(p, x):
                h = (p["hidden"] / n ** 10 / n ** 10) @ x
                h = h * jnp.sqrt(h.shape[0]) ** 3 * (1 / n)
                return p["readout"].astype(jnp.float64) @ (3.0 * h / 3.0)

            return init, apply

        h = replace(EXAMPLES["maximal_update"][1], weights={
            "hidden": Weight(rate_exponent=5), "readout": Weight(rate_exponent=-7)})
        self.assertEqual(exponents(adapt(family, h)), [(1, "n", "identity", -39, 40, 5),
                                                       ("n", 1, "identity", 0, -41, -7)])

    def test_a_changed_network_changes_the_manifest(self):
        """The reader reads what the code says: one more factor n moves one exponent by two."""
        family, h = EXAMPLES["maximal_update"]
        plain = exponents(adapt(family, h))
        self.assertEqual(plain, [(1, "n", "identity", 0, 0, 2), ("n", 1, "identity", 0, -2, -2)])
        forward = applied(lambda n, p, x: n * maximal_update(n)[1](p, x))
        self.assertEqual(exponents(adapt(forward, h)),
                         [plain[0], ("n", 1, "identity", 2, -2, -2)])
        init = drawn(lambda n, a, b: (normal(a, n, 1), normal(b, 1, n)))
        self.assertEqual(exponents(adapt(init, h)), [plain[0], ("n", 1, "identity", 0, 0, -2)])

    def test_width_must_stay_symbolic(self):
        """Python that needs a number for n is rejected with a reason, naming the line."""
        branch = r"the network branches on the width: {} at test_scaling_frontend\.py:\d+, in {}"
        apply = r"apply\(params, x\) on an input of size 1"
        cases = [
            (lambda n: (relu if n > 100 else maximal_update)(n), branch.format("n > 100", r"family\(n\)")),
            (applied(lambda n, p, x: maximal_update(n)[1](p, x) * len(range(n)) / n),
             branch.format(r"operator\.index\(n\)", apply)),
            (applied(lambda n, p, x: maximal_update(n)[1](p, x) * int(n) / n),
             branch.format(r"int\(n\)", apply)),
            (applied(lambda n, p, x: maximal_update(n)[1](p, x) * float(n) / n),
             branch.format(r"float\(n\)", apply)),
            (applied(lambda n, p, x: maximal_update(n)[1](p, x) * math.sqrt(n) / jnp.sqrt(n)),
             branch.format(r"float\(n\)", apply)),
            (applied(lambda n, p, x: maximal_update(n)[1](p, x) * n ** 0.5 / jnp.sqrt(n)),
             r"non-integer powers.*Write jnp.sqrt\(n\)"),
            (applied(lambda n, p, x: maximal_update(n)[1](p, x) * n ** -1 * n),
             r"negative powers.*Write jnp.sqrt\(n\)"),
        ]
        self.assertRejected(cases)

    def test_python_decisions_on_the_width(self):
        """JAX answers bool(n % 128), n == 128 and n > 0 without an error, so every truth value,
        comparison and conversion of n in the user's code is a rejection, even when that code
        catches it. JAX's own shape checks keep working, and the width class is restored."""
        family, h = EXAMPLES["maximal_update"]
        width, = jax.export.symbolic_shape("n")
        cls = type(width)
        before = dict(vars(cls))

        def readout(scale):
            """The review's network: maximal update, with the readout scaled by `scale(n)`."""
            return drawn(lambda n, a, b: (normal(a, n, 1), normal(b, 1, n) * scale(n)))

        def caught(n):
            try:
                return 1 / n if n == 128 else 1 / n
            except ValueError:
                return 1 / n

        def hidden(n):
            size = n if n % 2 else n + 1
            return lambda key: {"hidden": normal(jax.random.split(key)[0], size, 1),
                                "readout": normal(jax.random.split(key)[1], 1, size) / n}, \
                maximal_update(n)[1]

        branch = "the network branches on the width: "
        cases = [
            (readout(lambda n: 1 / n if n % 128 else 1 / jnp.sqrt(n)),
             branch + r"bool\(mod\(n, 128\)\) at .*, in init\(key\)"),
            (readout(lambda n: 1 / n if n // 1024 else 1 / jnp.sqrt(n)), branch + r"bool\(floordiv"),
            (readout(lambda n: 1 / jnp.sqrt(n) if n == 128 else 1 / n), branch + "n == 128"),
            (readout(lambda n: 1 / n if n != 128 else 1 / jnp.sqrt(n)), branch + "n != 128"),
            (readout(lambda n: 1 / n if n > 0 else 1.0), branch + "n > 0"),
            (readout(lambda n: 1 / max(n, 1)), branch + "n < 1"),
            (readout(lambda n: 1 / n if 128 <= n else 1.0), branch + "n >= 128"),
            (readout(caught), branch + "n == 128"),
            (hidden, branch + r"bool\(mod\(n, 2\)\)"),
            (applied(lambda n, p, x: maximal_update(n)[1](p, x) * math.log(n) / math.log(n)),
             branch + r"float\(n\)"),
        ]
        self.assertRejected(cases)
        self.assertEqual(dict(vars(cls)), before)
        self.assertTrue(bool(width % 128))
        self.assertFalse(width == 128)

    def test_code_that_tests_for_a_symbolic_width(self):
        """A documented limit: code that asks whether n is symbolic, without converting it, is
        read on its symbolic branch."""
        family, h = EXAMPLES["maximal_update"]
        for symbolic in (lambda n: not isinstance(n, int), lambda n: f"{n}" == "n"):
            odd = applied(lambda n, p, x: maximal_update(n)[1](p, x)
                          * (1.0 if symbolic(n) else 2.0))
            self.assertEqual(adapt(odd, h), adapt(family, h))

    def test_draw_dtypes(self):
        """A draw in fewer bits than float32 is not a standard Gaussian: bfloat16 has 128 values
        near zero, float8 draws are biased, and float8_e8m0fnu draws are NaN."""
        family, h = EXAMPLES["maximal_update"]
        cast = lambda dtype: drawn(lambda n, a, b: (
            jax.random.normal(a, (n, 1), dtype).astype(jnp.float32), normal(b, 1, n) / n))
        for dtype in (jnp.float32, jnp.float64):
            self.assertEqual(adapt(cast(dtype), h), adapt(family, h))
        self.assertRejected([(cast(dtype), f"dtype float32 or float64 .*not dtype={dtype.__name__}")
                             for dtype in (jnp.float16, jnp.bfloat16, jnp.float8_e4m3fn,
                                           jnp.float8_e5m2, jnp.float8_e8m0fnu)])

    def test_jax_random_normal_must_be_jax_s_own(self):
        """adapt trusts JAX's function, not whatever jax.random.normal names when it runs."""
        family, h = EXAMPLES["maximal_update"]
        genuine, expected = jax.random.normal, adapt(family, h)
        for other in (lambda key, shape=(), dtype=float: jax.random.uniform(key, shape, dtype, -1., 1.),
                      jax.jit(genuine, static_argnums=(1, 2))):
            try:
                jax.random.normal = other
                with self.assertRaisesRegex(ValueError, "not JAX's own function"):
                    adapt(family, h)
            finally:
                jax.random.normal = genuine
        self.assertEqual(adapt(family, h), expected)

    def test_adapt_leaves_no_recorder_in_the_jit_cache(self):
        """A jitted helper traced inside adapt still runs afterwards, also when adapt rejects."""
        family, h = EXAMPLES["maximal_update"]
        draw = jax.jit(lambda key: jax.random.normal(key, (1,)))

        def drawing(n):
            init, apply = family(n)

            def init_and_draw(key):
                draw(jax.random.split(key)[0])  # reuses a key of init, so adapt rejects
                return init(key)
            return init_and_draw, apply
        with self.assertRaisesRegex(ValueError, "is used twice"):
            adapt(drawing, h)
        self.assertEqual(draw(jax.random.key(1)).shape, (1,))

    def test_integer_arithmetic_on_the_width(self):
        """JAX integers wrap around: jnp.asarray(n) ** 3 is n^3 mod 2^32 in int32. Arithmetic on n
        in Python, and on floats, is exact."""
        family, h = EXAMPLES["maximal_update"]
        integer = r"integer arithmetic on the width: {} gives int"
        scaled = lambda scale: drawn(lambda n, a, b: (normal(a, n, 1), normal(b, 1, n) * scale(n)))
        for exact in (lambda n: n / jnp.sqrt(n ** 3) / jnp.sqrt(n),
                      lambda n: n / jnp.sqrt(jnp.asarray(n, float) ** 3) / jnp.sqrt(n)):
            self.assertEqual(adapt(scaled(exact), h), adapt(family, h))
        self.assertRejected([
            (scaled(lambda n: n / jnp.sqrt(jnp.asarray(n) ** 3) / jnp.sqrt(n)),
             integer.format("integer_pow")),
            (scaled(lambda n: 1 / (jnp.asarray(n) * 1)), integer.format("mul")),
            (scaled(lambda n: jnp.asarray(n).astype(jnp.int8) / n ** 2),
             r"integer arithmetic on the width: convert_element_type gives int8"),
            (scaled(lambda n: jnp.asarray(n).astype(bool) / n),
             r"integer arithmetic on the width: convert_element_type gives bool"),
        ])

    def test_parameter_containers(self):
        """apply is read on the parameters rebuilt from their leaves. Only dicts, lists and
        tuples rebuild them unchanged; any other node, such as the review's dataclass whose
        __post_init__ rescales a leaf, is rejected."""
        def wrapped(box, unbox=lambda p: p):
            def family(n):
                init, apply = maximal_update(n)
                return lambda key: box(init(key)), lambda p, x: apply(unbox(p), x)
            return family

        @dataclass
        class Rescaled:
            hidden: jax.Array
            readout: jax.Array
            fresh: bool = True

            def __post_init__(self):
                if not self.fresh:
                    self.readout = self.readout / 16

        jax.tree_util.register_pytree_node(
            Rescaled, lambda p: ((p.hidden, p.readout), None), lambda _, c: Rescaled(*c, fresh=False))
        Pair = namedtuple("Pair", "hidden readout")
        family, h = EXAMPLES["maximal_update"]
        for box, unbox, prefix in ((lambda p: [p], lambda p: p[0], "0/"),
                                   (lambda p: ({"w": (p,)},), lambda p: p[0]["w"][0], "0/w/0/")):
            nested = replace(h, weights={prefix + k: w for k, w in h.weights.items()})
            self.assertEqual(exponents(adapt(wrapped(box, unbox), nested)), exponents(adapt(family, h)))
        self.assertRejected([
            (wrapped(lambda p: Rescaled(**p), lambda p: vars(p)), r"init returns a Rescaled at params:"),
            (wrapped(lambda p: Pair(**p), lambda p: p._asdict()), r"init returns a Pair at params:"),
            (wrapped(OrderedDict), r"init returns a OrderedDict at params:"),
            (wrapped(lambda p: {**p, "bias": None}), r"init returns a NoneType at params\['bias'\]"),
            (wrapped(lambda p: [jax.tree_util.Partial(dict, p)], lambda p: p[0]()),
             r"init returns a Partial at params\[0\]"),
        ])

    def test_output_layer_is_linear(self):
        """A ReLU on the output is rejected by adapt, not left for Lean."""
        self.assertRejected([(applied(lambda n, p, x: jax.nn.relu(maximal_update(n)[1](p, x))),
                              "the output of a linear last layer")])

    def test_sizes(self):
        """A hidden size is exactly n; a fixed size is an integer."""
        for size in (lambda n: 2 * n, lambda n: n + 1, lambda n: n // 2, lambda n: n * n):
            def family(n, size=size):
                def init(key):
                    a, b = jax.random.split(key)
                    return {"hidden": normal(a, size(n), 1), "readout": normal(b, 1, size(n)) / n}
                return init, maximal_update(n)[1]
            self.assertRejected([(family, "has a side of size .*hidden size must be exactly n")])

    def test_random_draws_outside_the_language(self):
        """Only jax.random.normal is recorded. Every other draw names it in its rejection."""
        named = r"unsupported random operation 'random_bits'.*jax\.random\.normal\(key, shape"
        sqrt3 = 3 ** 0.5
        cases = [
            (drawn(lambda n, a, b: (jax.random.uniform(a, (n, 1), minval=-sqrt3, maxval=sqrt3),
                                    normal(b, 1, n) / n)), named),
            (drawn(lambda n, a, b: (jax.random.truncated_normal(a, -2, 2, (n, 1)),
                                    normal(b, 1, n) / n)), named),
            (drawn(lambda n, a, b: (prebound_normal(a, (n, 1)), normal(b, 1, n) / n)), named),
            (drawn(lambda n, a, b: (jax.random.bits(a, (n, 1)).astype(float), normal(b, 1, n) / n)),
             named),
            # The orthogonal initializer needs a concrete n before it draws anything.
            (drawn(lambda n, a, b: (jax.nn.initializers.orthogonal()(a, (n, 1)), normal(b, 1, n) / n)),
             r"init\(key\) cannot be traced.*jax\.random\.normal\(key, shape"),
            # Loaded weights have a fixed size, which a symbolic width cannot match.
            (drawn(lambda n, a, b: (jnp.asarray(np.ones((5, 1))), normal(b, 1, n) / n)),
             r"apply\(params, x\) .* cannot be traced.*got \(n,\) and \(5,\)"),
            (drawn(lambda n, a, b: (jnp.ones((n, 1)), normal(b, 1, n) / n)),
             r"weight 'hidden' is not a draw of jax\.random\.normal .*, but the constant 1"),
            (applied(lambda n, p, x: p["readout"] @ (p["hidden"] @ x
                                                     * jax.random.normal(jax.random.key(0), (n,)))),
             r"unsupported random operation 'random_seed'"),
        ]
        self.assertRejected(cases)

    def test_initializers_normal_is_not_recorded(self):
        """jax.nn.initializers.normal calls JAX's internal normal, not the module attribute that
        adapt replaces, so its draw is inlined and rejected."""
        init = drawn(lambda n, a, b: (jax.nn.initializers.normal(1.0)(a, (n, 1)), normal(b, 1, n) / n))
        self.assertRejected([(init, r"unsupported random operation 'random_bits'.*initializers")])

    def test_keys(self):
        """Every draw has its own key from jax.random.split of the init key, nested or not."""
        def keyed(hidden, readout):
            """Draw the two weights from the keys `hidden(key)` and `readout(key)`."""
            return lambda n: (lambda key: {"hidden": normal(hidden(key), n, 1),
                                           "readout": normal(readout(key), 1, n) / n},
                              maximal_update(n)[1])

        split = jax.random.split
        family, h = EXAMPLES["maximal_update"]
        for accepted in (keyed(lambda k: split(k)[0], lambda k: split(k, 3)[1]),
                         keyed(lambda k: split(split(k)[1])[0], lambda k: split(split(k)[1])[1]),
                         lambda n: (jax.jit(family(n)[0]), jax.jit(family(n)[1]))):
            self.assertEqual(adapt(accepted, h), adapt(family, h))
        cases = [
            (keyed(lambda k: split(k)[0], lambda k: split(k)[0]), r"split\(key\)\[0\] is used twice"),
            (keyed(lambda k: split(k)[0], lambda k: split(split(k)[0])[0]), "is used twice"),
            (keyed(lambda k: k, lambda k: split(k)[1]), "called with the init key itself"),
            (keyed(lambda k: jax.random.fold_in(k, 0), lambda k: jax.random.fold_in(k, 1)),
             "unsupported random operation 'random_fold_in'"),
            (keyed(lambda k: jax.random.key(0), lambda k: split(k)[1]),
             "unsupported random operation 'random_seed'"),
            (keyed(lambda k: jax.random.PRNGKey(0), lambda k: split(k)[1]),
             "unsupported random operation 'random_seed'"),
            (drawn(lambda n, a, b: (lambda w: (w.T, w / n))(normal(a, 1, n))),
             "'hidden' and 'readout' are the same draw"),
        ]
        self.assertRejected(cases)

    def test_initial_scale_outside_the_law(self):
        """A weight starts as one draw times a power of √n, exactly: no constant, no shift."""
        cases = [
            (drawn(lambda n, a, b: (1.25 * normal(a, n, 1), normal(b, 1, n) / n)),
             r"'hidden' starts with standard deviation 5/4"),
            (drawn(lambda n, a, b: (2 ** 0.5 * normal(a, n, 1), normal(b, 1, n) / n)),
             r"'hidden' starts with standard deviation 6369051672525773/4503599627370496"),
            (drawn(lambda n, a, b: (normal(a, n, 1), normal(b, 1, n) * n / 256)),
             r"'readout' starts with standard deviation 1/256 \* n\^1"),
            (drawn(lambda n, a, b: (normal(a, n, 1) * jnp.sqrt(jnp.sqrt(n)), normal(b, 1, n) / n)),
             r"n\^1/4: a power of n must be a multiple of 1/2"),
            (drawn(lambda n, a, b: (1.0 + normal(a, n, 1), normal(b, 1, n) / n)),
             r"unsupported JAX operation 'add'\. A weight must be one draw"),
            (drawn(lambda n, a, b: (-normal(a, n, 1), normal(b, 1, n) / n)), "unsupported JAX operation 'neg'"),
            (drawn(lambda n, a, b: (normal(a, n, 1), (lambda w: w / jnp.sqrt(jnp.mean(w ** 2)))(
                normal(b, 1, n)))), "unsupported JAX operation 'integer_pow'"),
        ]
        self.assertRejected(cases)

    def test_unrepresentable_samples_and_empty_chain(self):
        """Fail before a zero divisor, an empty chain or a lost sample reaches the manifest."""
        h = Hyperparameters({}, 1, [1], [1], optimizer=SGD)
        with self.assertRaisesRegex(ValueError, "no weight matrix"):
            adapt(lambda n: (lambda k: {}, lambda p, x: x), h)
        with self.assertRaisesRegex(ValueError, "divisor"):
            adapt(single(lambda p, x: (p["w"] @ x) / 0., 1, 1),
                  replace(h, weights={"w": Weight(rate_exponent=0)}))
        family, h = EXAMPLES["neural_tangent"]
        with jax.enable_x64(False):
            for sample in ({"input": ["1e-50"]}, {"target": ["1e50"]}):
                bad = replace(h, **sample)
                with self.subTest(sample=sample), self.assertRaisesRegex(ValueError, "sample"):
                    adapt(family, bad)
                with self.assertRaisesRegex(ValueError, "sample"):
                    train_step(None, None, 16, bad)

    def test_output_and_sample_sizes(self):
        """One array comes out, and the sample has the sizes of the network's input and output."""
        family, h = EXAMPLES["maximal_update"]
        for box in (lambda y: (y,), lambda y: [y], lambda y: {"y": y}):
            self.assertRejected([(applied(lambda n, p, x: box(maximal_update(n)[1](p, x))),
                                  "must return one vector")])
        family, h = EXAMPLES["deep_relu"]
        for sample, message in (
                ({"input": ["1", "2", "3", "4"]}, "sample input has size 4, but the network takes "
                                                   "an input of size 3"),
                ({"input": ["1", "2"]}, "sample input has size 2, but the network takes an input "
                                        "of size 3"),
                ({"target": ["1"]}, "sample target has size 1, but the network returns an output "
                                    "of size 2"),
                ({"target": ["1", "2", "3"]}, "sample target has size 3, but the network returns "
                                              "an output of size 2")):
            with self.subTest(sample=sample), self.assertRaisesRegex(ValueError, message):
                adapt(family, replace(h, **sample))
        # jnp.einsum broadcasts an input of size one, which the reader rejects: still the sample.
        def einsum(n):
            def apply(p, x):
                first, second, last = p
                return jax.nn.relu(jax.nn.relu(jnp.einsum("i,io->o", x, first)) @ second) @ last
            return deep_relu(n)[0], apply

        self.assertEqual(adapt(einsum, h), adapt(family, h))
        with self.assertRaisesRegex(ValueError, "the sample input has size 1, but the network "
                                                "takes an input of size 3"):
            adapt(einsum, replace(h, input=["1"]))

    def test_relu_rule_order_and_pin(self):
        """The JAX pin must match the installed version."""
        with patch.object(jax, "__version__", "other"), self.assertRaisesRegex(
                ValueError, "JAX other.*requirements.txt"):
            adapt(*EXAMPLES["relu"])

    def test_custom_derivatives_are_ignored(self):
        """A custom_jvp or custom_vjp maps its primal body: a custom derivative rule changes the
        user's own training, not the certificate, whose gradient Lean derives from the IR."""
        family, h = EXAMPLES["maximal_update"]

        @jax.custom_vjp
        def no_gradient(v):
            return v
        no_gradient.defvjp(lambda v: (v, None), lambda _, g: (jnp.zeros_like(g),))

        @jax.custom_jvp
        def doubled_gradient(v):
            return 1.0 * v
        doubled_gradient.defjvp(lambda primals, tangents: (1.0 * primals[0], 2.0 * tangents[0]))

        @jax.custom_jvp
        def frozen_at_sample(w, x):
            return w @ x
        frozen_at_sample.defjvp(lambda primals, tangents: (
            primals[0] @ primals[1], jnp.where(primals[1][0] == 0.9, 0., tangents[0] @ primals[1])))

        for rule in (no_gradient, doubled_gradient, jax.jit(no_gradient)):
            changed = applied(lambda n, p, x: p["readout"] @ rule(p["hidden"] @ x))
            with self.subTest(rule=rule):
                self.assertEqual(adapt(changed, h), adapt(family, h))
        changed = applied(lambda n, p, x: p["readout"] @ frozen_at_sample(p["hidden"], x))
        self.assertEqual(adapt(changed, h), adapt(family, h))

        @jax.custom_jvp
        def leaky_derivative(x):
            return jnp.maximum(x, 0.)
        leaky_derivative.defjvp(lambda primals, tangents: (
            leaky_derivative(primals[0]),
            jax.lax.select(primals[0] > 1e-30, tangents[0], 0.1 * tangents[0])))
        family, h = EXAMPLES["relu"]
        changed = applied(lambda n, p, x: p["readout"] @ leaky_derivative(p["hidden"] @ x))
        self.assertEqual(adapt(changed, h), adapt(family, h))

    def test_factor_token(self):
        """The factor comes from the exact field, never from the reason text."""
        for token in ("-13/17", "0", "3", "-1"):
            verdict = {"status": "proved", "reason": "Fixed factor 5.", "factor": token}
            self.assertEqual(reported_factor(verdict), Fraction(token))
        for bad in ("0.125", ".125", "1/2.3", "3/7 2", "3/0", "12e3", "1//2", " 1", "none", 3):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                reported_factor({"status": "proved", "reason": "", "factor": bad})
        for verdict in ({"status": "proved", "reason": "Fixed factor 1/2."},
                        {"status": "unknown", "reason": "", "factor": "1/2"}):
            with self.subTest(verdict=verdict), self.assertRaises(ValueError):
                reported_factor(verdict)

    def test_duplicate_keys(self):
        """Reject duplicate rates in either order and duplicates nested inside reports."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "double.json"
            for first, last in (("9", "3/7"), ("3/7", "9")):
                path.write_text(f'{{"learning_rate":"{first}","learning_rate":"{last}"}}')
                with self.assertRaisesRegex(ValueError, "duplicate JSON key 'learning_rate'"):
                    certify_file(path, Path(folder) / "report.json")
        with self.assertRaisesRegex(ValueError, "duplicate JSON key 'name'"):
            parse_json('{"declarations":[{"name":"first","name":"second"}]}')

    def test_the_ir_computes_the_same_function(self):
        for name, (family, h) in EXAMPLES.items():
            setup = adapt(family, h)
            for n in (5, 40):
                with self.subTest(example=name, width=n):
                    init, apply = family(n)
                    params = init(jax.random.key(n))
                    x = np.random.default_rng(n).normal(size=len(h.input))
                    if isinstance(params, list):  # The deep examples store (input, output).
                        ordered = [np.asarray(w).T for w in params]
                    else:
                        ordered = [np.asarray(params[k]) for k in ("hidden", "readout")]
                    np.testing.assert_allclose(apply(params, x), evaluate(setup, ordered, n, x),
                                               atol=1e-12)

    def test_functions_outside_the_language(self):
        h = Hyperparameters({"w": Weight(rate_exponent=0)}, 1, [1], [1], optimizer=SGD)
        relu_spelling = r"ReLU, written jax\.nn\.relu\(h\) or jnp\.maximum\(h, 0\)"
        cases = [
            (single(lambda p, x: p["w"] @ x + 1, 2, 1), "Biases"),
            (single(lambda p, x: jnp.tanh(p["w"] @ x), "n", 1), "unsupported JAX operation 'tanh'"),
            (single(lambda p, x: -2 * (p["w"] @ x), 1, 1), "positive"),
            (single(lambda p, x: p["w"] @ (p["w"] @ x), 1, 1), "used twice"),
            (single(lambda p, x: jax.nn.relu(x), 1, 1), "ReLU must follow"),
            (single(lambda p, x: x, 1, 1), "does not depend on the weights"),
            (single(lambda p, x: (p["w"] @ x).sum(), "n", 1), "unsupported JAX operation 'reduce_sum'"),
            (single(lambda p, x: (lambda z: z * (z > 0))(p["w"] @ x), 1, 1),
             "unsupported JAX operation 'gt'.*" + relu_spelling),
            (single(lambda p, x: (lambda z: jnp.where(z > 0, z, 0.))(p["w"] @ x), 1, 1),
             "unsupported JAX operation 'gt'.*" + relu_spelling),
            (single(lambda p, x: jax.nn.leaky_relu(p["w"] @ x), 1, 1), relu_spelling),
            (single(lambda p, x: 2.0 * (p["w"] @ x), 1, 1),
             "multiplies weight 'w' by 2, but the IR allows only a power of n"),
            (single(lambda p, x: 3.0 * (p["w"] @ x) * (1 / 3), 1, 1),
             r"by 18014398509481983/18014398509481984.*\* \(1 / 3\) does not cancel \* 3"),
            (single(lambda p, x: jnp.sqrt(2.0) * (p["w"] @ x), 1, 1),
             "the square root of 2 is not rational"),
            (single(lambda p, x: (p["w"] @ x) / (x.shape[0] + p["w"].shape[0]), 1, 1),
             "multiplies weight 'w' by 1/2"),
        ]
        self.assertRejected(cases, h)
        family, base = EXAMPLES["maximal_update"]
        self.assertRejected([(applied(lambda n, p, x: maximal_update(n)[1](p, x) / (n + 1)),
                              "the width expression n \\+ 1 is not a constant times a power of n")])

    def test_code_that_a_trace_does_not_show_plainly(self):
        """Loops, casts and checkpoints must not pass for a plain chain."""
        family, h = EXAMPLES["neural_tangent"]
        n_hidden = lambda p, x: p["hidden"] @ x
        readout = lambda p, v: p["readout"] @ v / jnp.sqrt(v.shape[0])

        def dead_code(p, x):
            p["readout"] @ n_hidden(p, x)
            return p["hidden"][:1] @ x

        double = lambda v: jax.lax.fori_loop(0, 3, lambda _, u: 2.0 * u, v)
        cases = [
            (lambda p, x: readout(p, double(n_hidden(p, x))), "'scan'"),
            (lambda p, x: readout(p, jax.lax.map(lambda u: u, n_hidden(p, x))), "'scan'"),
            (lambda p, x: readout(p, n_hidden(p, x).astype(jnp.int32)), "'convert_element_type'"),
            (lambda p, x: readout(p, jax.checkpoint(lambda v: 2.0 * v)(n_hidden(p, x))), "unsupported JAX operation"),
            (lambda p, x: readout(p, jax.lax.stop_gradient(n_hidden(p, x))), "'stop_gradient'"),
            (dead_code, "unsupported JAX operation|does not depend on"),
        ]
        self.assertRejected([(lambda n, apply=apply: (family(n)[0], apply), message)
                             for apply, message in cases], h)
        # Nested jit is the same function and is accepted.
        self.assertEqual(adapt(lambda n: (family(n)[0], jax.jit(family(n)[1])), h), adapt(family, h))

    def test_disagreement_with_the_declaration(self):
        family, h = EXAMPLES["neural_tangent"]
        cases = [replace(h, weights={**h.weights, "extra": Weight(rate_exponent=0)}),
                 replace(h, weights={"hidden": Weight(rate_exponent=0)})]
        for declared in cases:
            with self.subTest(declared=declared), self.assertRaisesRegex(
                    ValueError, "the declaration names the weights"):
                adapt(family, declared)

    def test_exact_numbers_only(self):
        h = Hyperparameters({}, "0.1", [1], [1], optimizer=SGD)
        self.assertEqual(h.learning_rate, Fraction(1, 10))
        for bad in (0.1, True, None):
            with self.assertRaisesRegex(ValueError, "not exact"):
                Hyperparameters({}, bad, [1], [1], optimizer=SGD)
        with self.assertRaisesRegex(ValueError, "twice the power"):
            Weight(rate_exponent=0.5)


class TrainingTests(unittest.TestCase):
    def test_invalid_tableaus(self):
        """Check row lengths and final weights before any user code runs."""
        _, h = EXAMPLES["neural_tangent"]
        for a, b in (([], []), ([[]], []), ([[]], [1, 1]), ([[], []], [1, 1]), ([[1]], [1])):
            with self.subTest(a=a, b=b), self.assertRaisesRegex(ValueError, "Runge-Kutta"):
                train_step(None, None, 16, replace(h, optimizer=RungeKutta(a, b)))

    def test_float32_movement(self):
        """At n = 256 the rate is subnormal but the gradient times the rate is normal."""
        n, key = 256, jax.random.key(11)
        _, base = EXAMPLES["neural_tangent"]
        h = replace(base, learning_rate="1/8", input=[1], target=[1])
        scaled = replace(h, weights={"hidden": Weight(rate_exponent=-32),
                                     "readout": Weight(rate_exponent=-32)})

        def forward(p, x):
            """Undo n⁻⁸ storage separately at the two layers."""
            return (p["readout"] @ ((p["hidden"] @ x) * n ** 8.0)) * n ** 7.5

        with jax.enable_x64(False):
            init, apply = neural_tangent(n)
            before = init(key)
            small = {k: v * n ** -8 for k, v in before.items()}
            for run in (lambda f: f, jax.jit):
                step = run(lambda p: train_step(forward, p, n, scaled))(small)
                after = run(lambda p: train_step(apply, p, n, h))(before)
                for k in small:
                    self.assertFalse(np.array_equal(step[k], small[k]))
                    np.testing.assert_array_equal((step[k] - small[k]) * n ** 8.0,
                                                  after[k] - before[k])
            for rate in ("1e-500", "1e-60"):
                with self.subTest(rate=rate), self.assertRaisesRegex(ValueError, "represent"):
                    train_step(apply, before, n, replace(h, learning_rate=rate))

    def test_rescaled_rates(self):
        """Undo storage after a step, including when the combined rate exceeds host range."""
        n, key = 256, jax.random.split(jax.random.key(1), 3)[0]
        family, base = EXAMPLES["neural_tangent"]
        for wide, powers in ((False, (-9, 9)), (True, (-64, 67, 68))):
            with jax.enable_x64(wide):
                init, apply = family(n)
                before = init(key)
                for rate in ("1/8", "1/5", "1/3", "7/10"):
                    h = replace(base, learning_rate=rate, input=[1], target=[1])
                    for run in (lambda f: f, jax.jit):
                        ordinary = run(lambda p: train_step(apply, p, n, h))(before)
                        for power in powers:
                            with self.subTest(wide=wide, rate=rate, power=power, run=run):
                                scaled, settings = rescaled_ntp(power, h)
                                draw, forward = scaled(n)
                                step = run(lambda p: train_step(forward, p, n, settings))(draw(key))
                                for k in step:
                                    # JIT can fuse the final multiply-add in one coordinate
                                    # system. Allow one rounding unit at the matrix scale.
                                    eps = np.finfo(before[k].dtype).eps
                                    rounding = eps * np.max(abs(before[k]))
                                    restored = step[k] * n ** float(power)
                                    np.testing.assert_allclose(restored, ordinary[k], rtol=0,
                                                               atol=rounding)

    def test_scale_at_the_largest_exponent(self):
        """A coefficient just above the largest finite value still gives the exact update."""
        from scaling_frontend.optimizer import _scaled_update
        cases = ((jnp.float32, Fraction(2 ** 128 - 2 ** 100), Fraction(1, 2 ** 32)),
                 (jnp.float16, Fraction(65530), Fraction(1, 8)))
        for dtype, rate, gradient in cases:
            value = jnp.full(4, float(gradient), dtype)
            exact = float(rate * gradient)
            for run in (lambda f: f, jax.jit):
                with self.subTest(dtype=dtype, run=run):
                    result = run(lambda v: _scaled_update(v, rate, 1, 0))(value)
                    self.assertTrue(bool(jnp.all(jnp.isfinite(result))))
                    np.testing.assert_allclose(np.asarray(result, np.float64), exact,
                                               rtol=2 * float(jnp.finfo(dtype).eps))

    def test_sgd_matches_the_coordinate_formula(self):
        """Compare autodiff to the closed-form SGD step of the two-layer linear network."""
        for name in ("standard", "maximal_update", "neural_tangent"):
            family, h = EXAMPLES[name]
            eta, x, y = float(h.learning_rate), float(h.input[0]), float(h.target[0])
            for n in (1, 3, 17):
                with self.subTest(recipe=name, width=n):
                    init, apply = family(n)
                    params = init(jax.random.key(n))
                    a, b = np.asarray(params["hidden"])[:, 0], np.asarray(params["readout"])[0]
                    hidden, readout = h.weights["hidden"], h.weights["readout"]
                    first, last = adapt(family, h).layers
                    m = n ** ((first.forward + last.forward) / 2)
                    li, lo = (eta * n ** (w.rate_exponent / 2) for w in (hidden, readout))
                    for _ in range(3):
                        g = (m * x * a @ b - y) * m * x
                        a, b = a - li * g * b, b - lo * g * a
                        params = train_step(apply, params, n, h)
                        np.testing.assert_allclose(params["hidden"][:, 0], a, atol=1e-12)
                        np.testing.assert_allclose(params["readout"][0], b, atol=1e-12)

    def test_runge_kutta_matches_the_three_statistics(self):
        """`stats_rkStep`: the step acts on all units by one 2x2 matrix, computed here from
        the statistics alone."""
        odd = RungeKutta(((), ("3/10",), ("-6/5", "7/10")), ("1/5", "-2/5", "9/10"))
        for name in ("maximal_update", "neural_tangent"):
            family, h = EXAMPLES[name]
            for method in (SGD, HEUN, RK4, odd):
                n, h = 7, replace(h, optimizer=method)
                eta, x, y = float(h.learning_rate), float(h.input[0]), float(h.target[0])
                hidden, readout = h.weights["hidden"], h.weights["readout"]
                first, last = adapt(family, h).layers
                m = n ** ((first.forward + last.forward) / 2)
                s = n ** (last.init_std / 2)
                li, lo = (eta * n ** (w.rate_exponent / 2) for w in (hidden, readout))
                init, apply = family(n)
                params = init(jax.random.key(3))

                def stats(p):
                    u, v = np.asarray(p["hidden"])[:, 0], np.asarray(p["readout"])[0]
                    return np.array([u @ u / n, v @ v / (n * s ** 2), m * u @ v])

                A, B, F = stats(params)
                r = li * lo * m ** 2

                def lift(q):
                    a, b, c, e = q
                    return np.array([
                        a * a * A + 2 * li / n * a * b * F + (li * m * s) ** 2 * b * b * B,
                        (lo * m / s) ** 2 * c * c * A + 2 * lo / (n * s ** 2) * c * e * F + e * e * B,
                        m * m * n * lo * a * c * A + m * m * s * s * n * li * b * e * B + (a * e + r * b * c) * F])

                start, stages = np.array([1.0, 0, 0, 1]), []
                advance = lambda row: start + sum(float(w) * k for w, k in zip(row, stages))
                for row in method.a:
                    q = advance(row)
                    stages.append(-(x * lift(q)[2] - y) * x * np.array([r * q[2], q[3], q[0], r * q[1]]))
                with self.subTest(recipe=name, stages=len(method.b)):
                    np.testing.assert_allclose(stats(train_step(apply, params, n, h)),
                                               lift(advance(method.b)), rtol=1e-12)

    def test_residual_factor(self):
        """At a large width the residual is multiplied by the factor that Lean reports."""
        n = 40_000
        for name in ("neural_tangent_heun", "neural_tangent_rk4"):
            family, h = EXAMPLES[name]
            setup = adapt(family, h)
            expected = factor(setup)
            self.assertEqual(residual_factor(certify(setup)), expected)
            init, apply = family(n)
            params = init(jax.random.key(0))
            x, y = jnp.array([float(h.input[0])]), float(h.target[0])
            before = float(apply(params, x)[0]) - y
            after = float(apply(train_step(apply, params, n, h), x)[0]) - y
            self.assertAlmostEqual(after / before, float(expected), delta=0.03)

    def test_relu_first_step_observable(self):
        h = EXAMPLES["relu"][1]
        eta, x, target = float(h.learning_rate), float(h.input[0]), float(h.target[0])
        for n in (1, 4, 13):
            init, apply = relu(n)
            p = init(jax.random.key(n + 40))
            u, w = np.asarray(p["hidden"])[:, 0], n * np.asarray(p["readout"])[0]
            output = np.mean(np.maximum(u * x, 0) * w)
            observable = (eta * x * (output - target)) ** 2 * np.mean((u * x > 0) * w ** 2)
            movement = np.mean((np.asarray(train_step(apply, p, n, h)["hidden"])[:, 0] - u) ** 2)
            np.testing.assert_allclose(movement, observable, atol=1e-12)

    def test_deep_relu_gradient(self):
        n, h = 5, EXAMPLES["deep_relu"][1]
        init, apply = deep_relu(n)
        p = init(jax.random.key(81))
        x, y = (np.array([float(q) for q in v]) for v in (h.input, h.target))
        a, b, c = [np.asarray(w).T for w in p]
        h1 = np.maximum(a @ x, 0)
        h2 = np.maximum(b @ h1, 0)
        delta3 = c @ h2 - y
        delta2 = (c.T @ delta3) * (b @ h1 > 0)
        delta1 = (b.T @ delta2) * (a @ x > 0)
        grads = np.outer(delta1, x), np.outer(delta2, h1), np.outer(delta3, h2)
        for i, (old, new, g) in enumerate(zip((a, b, c), train_step(apply, p, n, h), grads)):
            rate = float(h.learning_rate) * n ** (h.weights[str(i)].rate_exponent / 2)
            np.testing.assert_allclose(np.asarray(new).T, old - rate * g, atol=1e-12)


class VerificationTests(unittest.TestCase):
    """Exercise the independent verifier on edits that Lean itself can accept."""

    @classmethod
    def setUpClass(cls):
        """Use the shipped examples as inputs, under unrelated keys."""
        sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
        import verify_fc
        cls.fc = verify_fc
        cls.reports = {str(i): parse_json((REPORTS / f"{name}.json").read_text())
                       for i, name in enumerate(EXAMPLES)}

    def test_residual_report(self):
        """Recompute a product, check its obligations and recognize an unknown in any slot."""
        import verify
        node = {"rule": "orthogonal_second_moment", "scale": "-1/2",
                "parameters": {"variance": "2/1"}, "local_factor": "3/2",
                "status": "conditional", "obligations": [
                    "mean square(h) is integrable", "mean square(b) is integrable",
                    "pairing(h,b) is integrable", "E[pairing(h,b)] = 0",
                    "E[mean square(b)] ≤ (2) * E[mean square(h)]"]}
        chain = {"fixture": "test", "nodes": [node, node], "accepted": True,
                 "factor": "9/4", "status": "conditional",
                 "terminal_obligation": "The final stream mean square is integrable"}

        def check():
            """Run the JSON regression with a different fixture list."""
            text = json.dumps({"fixtures": [chain]})
            return verify.check_report(text, text)

        with patch.object(verify, "FIXTURES", {"test"}):
            self.assertEqual(check(), 1)
            obligations = node["obligations"]
            with patch.dict(node, obligations=obligations[::-1]):
                self.assertEqual(check(), 1)
            for extra in ("E[pairing(h,b)] = 1", obligations[0]):
                with patch.dict(node, obligations=obligations + [extra]), self.assertRaises(
                        AssertionError):
                    check()
            for edit in ({"parameters": {"variance": "7/1"}}, {"obligations": []},
                         {"local_factor": "1/1"}, {"status": "proved"}):
                with patch.dict(node, edit), self.assertRaises(AssertionError):
                    check()
            for edit in ({"factor": "3/2"}, {"terminal_obligation": ""}):
                with patch.dict(chain, edit), self.assertRaises(AssertionError):
                    check()
            unknown = dict(node, rule="unknown", parameters={}, status="unknown",
                           local_factor=None,
                           obligations=node["obligations"][:3] + ["No moment bound supplied"])
            chain.update(nodes=[unknown, node], status="unknown", accepted=False, factor=None)
            self.assertEqual(check(), 1)
            unknown["status"] = "conditional"
            with self.assertRaises(AssertionError):
                check()

    def test_inventory(self):
        """A protected theorem, a definition reference and a relabeled theorem must fail."""
        path = CERTIFICATES / "standard.lean"
        report = parse_json((REPORTS / "standard.json").read_text())
        source = path.read_text()
        with tempfile.TemporaryDirectory() as tmp:
            edited = Path(tmp) / "edited.lean"
            edited.write_text(source.replace("end Generated",
                              "protected theorem extra : True := by trivial\nend Generated"))
            output = self.fc.run("lake", "env", "lean", str(edited))
            with self.assertRaisesRegex(RuntimeError, "declarations differ"):
                self.fc.audit_certificate(report, edited, output)

        inventory = parse_json(self.fc.run("lake", "env", "lean", "--run",
                                           str(self.fc.INVENTORY), str(path)))
        self.fc.audit_declarations(report, inventory)
        for ref in ("network", "explosion_holds", "standard_fails"):
            changed = copy.deepcopy(report)
            verdict = next(v for v in changed["verdicts"] if v["constraint"] == "standard")
            verdict["theorem"] = ref
            with self.assertRaisesRegex(RuntimeError, "theorem reference"):
                self.fc.audit_declarations(changed, inventory)
        row = next(r for r in inventory if r["name"] == "Generated.standard_holds")
        for edit in ({"kind": "def"}, {"claim": "standard_fails"}, {"claim": None}):
            with patch.dict(row, edit), self.assertRaisesRegex(RuntimeError, "kind|proposition"):
                self.fc.audit_declarations(report, inventory)

    def test_equation_inventory(self):
        """Count source declarations even when they look like generated equations."""
        path = CERTIFICATES / "standard.lean"
        source = path.read_text()
        report = parse_json((REPORTS / "standard.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            edited = Path(tmp) / "edited.lean"

            def inventory(text):
                """Read the replay inventory, including real source ranges."""
                edited.write_text(text)
                return parse_json(self.fc.run("lake", "env", "lean", "--run",
                                              str(self.fc.INVENTORY), str(edited)))

            generated = source.replace("def method", "#print equations network\ndef method")
            self.fc.audit_declarations(report, inventory(generated))
            extras = ("theorem network.eq_2 : True := by trivial", "def network.eq_101 : Nat := 42")
            added = "\n".join((*extras, "private theorem hidden : True := by trivial", ""))
            rows = inventory(generated.replace("def network", added + "def network"))
            names = {row["name"] for row in rows}
            self.assertIn("Generated.network.eq_2", names)
            self.assertIn("Generated.network.eq_101", names)
            self.assertTrue(any(name.endswith(".Generated.hidden") for name in names))
            with self.assertRaisesRegex(RuntimeError, "declarations differ"):
                self.fc.audit_declarations(report, rows)
            # Once the definition exists, Lean itself reserves these names.
            for extra in extras:
                with self.subTest(extra=extra), self.assertRaisesRegex(
                        RuntimeError, "reserved name"):
                    inventory(source.replace("def method", extra + "\ndef method"))

    def test_reported_kinds(self):
        """A proved verdict must reference a theorem and report its actual kind."""
        verdict = {"constraint": "example", "status": "proved", "verdict": "holds",
                   "theorem": "example_holds", "kind": "theorem"}
        report = {"declarations": [{"name": "example_holds", "axioms": []},
                                   {"name": "witness_checked", "axioms": []}],
                  "verdicts": [verdict]}
        proof = {"name": "Generated.example_holds", "claim": "example_holds",
                 "kind": "theorem", "axioms": []}
        rows = [proof, {"name": "Generated.witness_checked", "claim": None,
                        "kind": "def", "axioms": []}]
        self.fc.audit_declarations(report, rows)
        for claimed, actual in (("def", "theorem"), ("theorem", "def"), ("def", "def")):
            with patch.dict(verdict, kind=claimed), patch.dict(proof, kind=actual):
                with self.assertRaisesRegex(RuntimeError, "kind"):
                    self.fc.audit_declarations(report, rows)
        del verdict["kind"]
        with self.assertRaisesRegex(RuntimeError, "kind"):
            self.fc.audit_declarations(report, rows)

    def test_control_selection(self):
        """Unused stages can precede or follow the slope that updates a ReLU network."""
        reports = copy.deepcopy(self.reports)
        for report in reports.values():
            if any(layer["activation"] == "relu" for layer in report["manifest"]["layers"]):
                report["manifest"]["optimizer"].update(a=[[], ["0"], ["0", "1"]],
                                                        b=["0", "1", "0"])
        case, = (c for c in self.fc.controls(reports) if c[1] == "method")
        self.assertEqual(case[2:4], (", [0, 1, 0]⟩", ", [0, 2, 0]⟩"))

    def test_syntax_is_not_a_control(self):
        """A parse error inside the intended theorem cannot discharge the control."""
        key, name, old, _, proof, reason = self.fc.controls(self.reports)[0]
        source = CERTIFICATES / f"{list(EXAMPLES)[int(key)]}.lean"
        ranges = self.fc.declaration_ranges(source)
        changed, span = self.fc.tamper(source.read_text(), ranges, name, old, "= )", proof)
        with tempfile.TemporaryDirectory() as tmp, \
                self.assertRaisesRegex(RuntimeError, "Expected rejection"):
            self.fc.check_rejection(Path(tmp) / "syntax.lean", changed, span, proof, reason)

    def test_adjacent_example_cannot_discharge(self):
        """An example beside the intended proof that fails after the change never counts:
        before the proof its error lies outside the proof's range, after it Lean never sees it."""
        source = (CERTIFICATES / "standard.lean").read_text()
        literal = re.search(r"^def input : ℚ := (.+)$", source, re.M)[1]
        check = f"example : input = {literal} := by decide +kernel\n"
        proof = "standard_holds"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "adjacent.lean"
            path.write_text(source)
            first, last = self.fc.declaration_ranges(path)[proof]
            after = source.find("\n", last) + 1
            for where, at in (("before", first), ("after", after)):
                with self.subTest(where=where):
                    path.write_text(source[:at] + check + source[at:])
                    ranges = self.fc.declaration_ranges(path)
                    changed, span = self.fc.tamper(path.read_text(), ranges, "input",
                                                   f":= {literal}", f":= {literal} + 1", proof)
                    with self.assertRaisesRegex(RuntimeError, "Expected rejection"):
                        self.fc.check_rejection(path, changed, span, proof, ".*")

    def test_control_replays_prefix(self):
        """Lean sees the certificate only up to the end of the intended proof's range."""
        text = "theorem a : True := x\ntheorem b : True := a\nend G\n"
        span = (0, len("theorem a : True := x"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prefix.lean"
            seen = []

            def lean(*errors):
                def run(*args, **kwargs):
                    seen.append(path.read_text())
                    return "\n".join(json.dumps({"severity": "error", "fileName": str(path),
                                                 "pos": {"line": line, "column": column},
                                                 "data": data})
                                     for line, column, data in errors)
                return run

            with patch.object(self.fc, "run", lean((1, 20, "bad"))):
                self.fc.check_rejection(path, text, span, "a", "bad")
            self.assertEqual(seen[-1], "theorem a : True := x")
            for errors in ([(1, 20, "bad"), (2, 20, "later")], [(2, 20, "later")],
                           [(1, 20, "other")], []):
                with self.subTest(errors=errors), patch.object(self.fc, "run", lean(*errors)), \
                        self.assertRaisesRegex(RuntimeError, "Expected rejection"):
                    self.fc.check_rejection(path, text, span, "a", "bad")


class LeanTests(unittest.TestCase):
    def test_rescaled_storage(self):
        """Storage at scale n⁻⁵ with compensating factors in the code is read exactly, and a step
        in float32 at width 256 stays finite."""
        def family(n):
            """Store both matrices at scale n⁻⁵ and compensate in the forward pass."""
            init, _ = neural_tangent(n)

            def apply(p, x):
                """Apply the two compensating factors."""
                return (p["readout"] @ ((p["hidden"] @ x) * jnp.sqrt(n) ** 10)) * jnp.sqrt(n) ** 9

            return lambda key: jax.tree_util.tree_map(lambda w: w / jnp.sqrt(n) ** 10, init(key)), apply

        h = Hyperparameters({"hidden": Weight(rate_exponent=-20),
                             "readout": Weight(rate_exponent=-20)},
                            "1/8", [1], [1], optimizer=SGD)
        setup = adapt(family, h)
        self.assertEqual(exponents(setup), [(1, "n", "identity", 10, -10, -20),
                                            ("n", 1, "identity", 9, -10, -20)])
        self.assertEqual(residual_factor(certify(setup)), factor(setup))
        with jax.enable_x64(False):
            init, apply = family(256)
            step = train_step(apply, init(jax.random.key(11)), 256, h)
            self.assertTrue(all(np.isfinite(w).all() for w in step.values()))

    def test_random_explicit_tableaus(self):
        """Check nonpreset methods, positive rates and signed samples against the exact solve."""
        rng = random.Random(20261229)
        family, base = EXAMPLES["neural_tangent"]
        for stages in range(2, 6):
            def coefficient():
                """A small signed rational for a stage or sample."""
                return Fraction(rng.choice((-3, -2, -1, 1, 2, 3)), rng.randint(1, 7))

            method = RungeKutta([[coefficient() for _ in range(i)] for i in range(stages)],
                                [coefficient() for _ in range(stages)])
            h = replace(base, optimizer=method, learning_rate=abs(coefficient()),
                        input=[coefficient()], target=[coefficient()])
            with self.subTest(h=h):
                setup = adapt(family, h)
                report = certify(setup)
                self.assertEqual(residual_factor(report), factor(setup))
                expected = "holds" if abs(factor(setup)) < 1 else "fails"
                self.assertEqual(verdicts(report)["step_size_stability"], (expected, "proved"))

    def test_nonrecipe_rates(self):
        """Slowing the readout permits a frozen or a moving hidden layer at fixed gain."""
        family, base = EXAMPLES["maximal_update"]
        for rate, movement in ((1, "fails"), (2, "holds")):
            h = replace(base, weights={"hidden": Weight(rate_exponent=rate),
                                       "readout": Weight(rate_exponent=-3)})
            with self.subTest(rate=rate):
                setup = adapt(family, h)
                report = certify(setup)
                for recipe in ("standard", "neural_tangent", "maximal_update"):
                    self.assertEqual(verdicts(report)[recipe], ("fails", "proved"))
                self.assertEqual(verdicts(report)["feature_learning"], (movement, "proved"))
                self.assertEqual(residual_factor(report), factor(setup))

    def test_opposite_layouts(self):
        """Use opposite matrix layouts and a pytree sorted in reverse evaluation order."""
        def family(n):
            """Only the first matrix is stored in input-output order."""
            init, _ = neural_tangent(n)

            def draw(key):
                """Reverse the path order relative to the two products."""
                p = init(key)
                return {"z": p["hidden"].T, "a": p["readout"]}

            return draw, lambda p, x: p["a"] @ (x @ p["z"]) / jnp.sqrt(n)

        ordinary, h = EXAMPLES["neural_tangent"]
        reordered = replace(h, weights={"z": h.weights["hidden"], "a": h.weights["readout"]})
        setup = adapt(family, reordered)
        self.assertEqual(setup.manifest(), adapt(ordinary, h).manifest())
        self.assertEqual(residual_factor(certify(setup)), factor(setup))
        n, key = 17, jax.random.key(31)
        init, apply = family(n)
        step = train_step(apply, init(key), n, reordered)
        init, apply = ordinary(n)
        expected = train_step(apply, init(key), n, h)
        np.testing.assert_allclose(step["z"].T, expected["hidden"])
        np.testing.assert_allclose(step["a"], expected["readout"])

    def test_method_that_never_updates(self):
        # Auditor A's Zero.json is deep_relu with its sole final weight set to zero. No theorem
        # covers it, and the SGD diagnostics must not be given for it.
        family, h = EXAMPLES["deep_relu"]
        report = certify(adapt(family, replace(h, optimizer=RungeKutta(((),), (0,)))))
        results = {v["constraint"]: v for v in report["verdicts"]}
        for c in ("feature_learning", "residual_factor", "step_size_stability"):
            with self.subTest(example="deep_relu", constraint=c):
                self.assertEqual(verdicts(report)[c], ("unknown", "unknown"))
                self.assertIsNone(results[c]["theorem"])
                if c != "step_size_stability":
                    self.assertIn("never updates the weights", results[c]["reason"])
        # Under the neural tangent recipe the theorems still decide: the residual factor is 1.
        family, h = EXAMPLES["neural_tangent"]
        report = certify(adapt(family, replace(h, optimizer=RungeKutta(((), (1,)), (0, 0)))))
        self.assertEqual(verdicts(report)["feature_learning"], ("fails", "proved"))
        self.assertEqual(verdicts(report)["residual_factor"], ("holds", "proved"))
        self.assertEqual(verdicts(report)["step_size_stability"], ("fails", "proved"))
        self.assertEqual(residual_factor(report), 1)

    def test_diagnostics_describe_sgd_for_other_methods(self):
        # A zero sum does not make every final weight zero.
        family, h = EXAMPLES["deep_relu"]
        method = RungeKutta(((), (1,)), (1, -1))
        report = certify(adapt(family, replace(h, optimizer=method)))
        results = {v["constraint"]: v for v in report["verdicts"]}
        for c in ("explosion", "feature_learning", "residual_factor"):
            with self.subTest(constraint=c):
                self.assertEqual(results[c]["status"], "diagnostic")
                self.assertTrue(results[c]["reason"].startswith("This prediction describes SGD only."))
                self.assertIn("declared method", results[c]["reason"])

    def test_lean_rejects_manifests_outside_the_language(self):
        good = adapt(*EXAMPLES["maximal_update_rk4"]).manifest()

        def changed(*path, value):
            doc = copy.deepcopy(good)
            *most, last = path
            spot = doc
            for key in most:
                spot = spot[key]
            spot[last] = value
            return doc

        missing = changed("schema", value=2)
        del missing["layers"][0]["init_std"]
        cases = [
            (changed("schema", value=1), "schema"), (changed("extra", value=1), "manifest fields"),
            (missing, "layer fields"), (changed("loss", value="mean_squared_error"), "unsupported loss"),
            (changed("optimizer", "method", value="adam"), "unsupported optimizer"),
            (changed("optimizer", "a", value=[[], ["1"]]), "Runge-Kutta tableau"),
            (changed("optimizer", "b", value=["2/4"]), "lowest terms"),
            (changed("learning_rate", value=0.1), "lowest terms"),
            (changed("learning_rate", value="-1"), "must be positive"),
            (changed("repeated_sample", "input", value=["1", "1"]), "declared input and output sizes"),
            (changed("layers", 0, "activation", value="tanh"), "not tanh"),
            (changed("layers", 0, "input", value=0), "positive integers"),
            (changed("layers", 0, "forward", value=0.5), "rejected manifest"),
            (changed("layers", 1, "input", value=3), "must form a chain"),
        ]
        with tempfile.TemporaryDirectory() as folder:
            for i, (doc, message) in enumerate(cases):
                path = Path(folder) / f"bad{i}.json"
                path.write_text(json.dumps(doc))
                done = run_certifier(path, Path(folder) / "report.json")
                with self.subTest(message=message):
                    self.assertEqual(done.returncode, 2, done.stderr)
                    self.assertIn("rejected manifest", done.stderr)
                    self.assertIn(message, done.stderr)

    def test_proved_verdicts_need_their_hypotheses(self):
        """Degenerate samples and other methods must not inherit a theorem they do not meet."""
        family, h = EXAMPLES["maximal_update"]
        for zero in ({"target": [0]}, {"input": [0]}):
            self.assertEqual(verdicts(certify(adapt(family, replace(h, **zero))))["feature_learning"],
                             ("fails", "proved"))
        family, h = EXAMPLES["standard"]
        self.assertEqual(verdicts(certify(adapt(family, replace(h, optimizer=HEUN))))["explosion"],
                         ("holds", "diagnostic"))
        family, h = EXAMPLES["relu"]
        for changed in (replace(h, input=[2]), replace(h, optimizer=RK4)):
            self.assertEqual(verdicts(certify(adapt(family, changed)))["feature_learning"],
                             ("holds", "diagnostic"))
        # With target 0 the preactivations move by a vanishing amount.
        self.assertEqual(verdicts(certify(adapt(family, replace(h, target=[0]))))["feature_learning"],
                         ("fails", "proved"))
        # With input 0 the residual is the negative target at every step.
        family, h = EXAMPLES["neural_tangent"]
        self.assertEqual(verdicts(certify(adapt(family, replace(h, input=[0]))))["step_size_stability"],
                         ("fails", "proved"))
        origin = certify(adapt(family, replace(h, input=[0], target=[0])))
        self.assertEqual(verdicts(origin)["step_size_stability"], ("holds", "proved"))
        self.assertEqual(residual_factor(origin), 0)

    def test_rescaled_networks_inherit_the_theorems(self):
        """The same network with factors in the code gets the same proved verdicts."""
        for name, other in (("maximal_update_rk4", "maximal_update_multipliers"),
                            ("maximal_update_multipliers", "maximal_update"),
                            ("relu", "relu_multipliers"), ("deep_relu", "deep_relu_multipliers")):
            family, h = EXAMPLES[name]
            rescaled, declaration = EXAMPLES[other]
            with self.subTest(example=name):
                plain = verdicts(certify(adapt(family, h)))
                moved = verdicts(certify(adapt(rescaled, replace(h, weights=declaration.weights))))
                self.assertEqual(moved, plain)
                self.assertEqual(plain["maximal_update"], ("holds", "proved"))
                if name.startswith("maximal_update"):
                    for constraint in ("explosion", "feature_learning", "residual_factor"):
                        self.assertEqual(plain[constraint][1], "proved")
                if name == "relu":
                    self.assertEqual(plain["feature_learning"], ("holds", "proved"))

    def test_bounded_scalar_models(self):
        """One hidden identity layer whose steps stay bounded has proved verdicts, also when
        it follows no recipe. On the sample and rate of the maximal_update example no fixed
        factor describes the residual."""
        report = verdicts(certify(adapt(*EXAMPLES["maximal_update"])))
        self.assertEqual(report["residual_factor"], ("fails", "proved"))
        self.assertEqual(report["step_size_stability"], ("fails", "proved"))
        family, h = EXAMPLES["slow_input"]
        setup = adapt(family, h)
        result = certify(setup)
        self.assertEqual(residual_factor(result), factor(setup))
        report = verdicts(result)
        for recipe in ("standard", "maximal_update", "neural_tangent"):
            self.assertEqual(report[recipe], ("fails", "proved"))
        self.assertEqual(report["explosion"], ("fails", "proved"))
        self.assertEqual(report["feature_learning"], ("fails", "proved"))
        for constraint in ("residual_factor", "step_size_stability"):
            self.assertEqual(report[constraint], ("holds", "proved"))
            reason = next(v["reason"] for v in result["verdicts"] if v["constraint"] == constraint)
            self.assertRegex(reason, rf"(?<![\d/]){factor(setup)}(?![\d/])")
        # Readout weights of scale one without a factor: the initial output grows.
        family = lambda n: (neural_tangent(n)[0], maximal_update(n)[1])
        h = replace(EXAMPLES["maximal_update"][1],
                    weights={"hidden": Weight(rate_exponent=2),
                             "readout": Weight(rate_exponent=-2)})
        report = verdicts(certify(adapt(family, h)))
        self.assertEqual(report["explosion"], ("holds", "proved"))
        self.assertEqual(report["stable_initialization"], ("fails", "proved"))

    def test_slow_input_stability_boundary(self):
        """At factor -1 a nonzero target determines the factor. A zero target does not."""
        family, h = EXAMPLES["slow_input"]
        h = replace(h, input=[1], learning_rate=2)
        # Check the zero target independently of the polynomial. Both residuals vanish
        # as width grows, even though the polynomial has magnitude one.
        zero = replace(h, target=[0])
        rms = []
        for n in (256, 4096, 65536):
            init, apply = family(n)
            residuals = np.empty((8, 2))
            for seed in range(8):
                params = init(jax.random.key(seed))
                for t in range(2):
                    params = train_step(apply, params, n, zero)
                    residuals[seed, t] = float(apply(params, jnp.array([1.0]))[0])
            rms.append(np.sqrt(np.mean(residuals ** 2, axis=0)))
        self.assertTrue(np.all(np.diff(rms, axis=0) < 0), rms)
        for target, expected in (([1], ("fails", "proved")), ([0], ("holds", "proved"))):
            with self.subTest(target=target):
                result = certify(adapt(family, replace(h, target=target)))
                report = verdicts(result)
                self.assertEqual(report["residual_factor"], ("holds", "proved"))
                self.assertEqual(report["step_size_stability"], expected)
                self.assertEqual(residual_factor(result), -1)
                step = next(v for v in result["verdicts"]
                            if v["constraint"] == "step_size_stability")
                self.assertEqual(reported_factor(step), -1 if target == [1] else 0)
        # Initial output exponent zero: a nonzero input determines the factor at a zero target.
        family, h = EXAMPLES["neural_tangent_heun"]
        report = verdicts(certify(adapt(family, replace(h, target=[0]))))
        self.assertEqual(report["step_size_stability"], ("fails", "proved"))

    def test_first_movement(self):
        """The two Heun directions contribute orthogonal components to muP movement."""
        n = 400_000
        for name, method in (("maximal_update", SGD), ("maximal_update", HEUN),
                             ("neural_tangent", RK4)):
            family, h = EXAMPLES[name]
            eta, x, y = h.learning_rate, h.input[0], h.target[0]
            s = eta * x * y
            t = eta * x * (y - 2 * x * s)
            if name == "neural_tangent":
                limit = 0  # Both hidden movement coefficients vanish.
            elif method == SGD:
                limit = s ** 2
            else:
                limit = (s * t / 2) ** 2 + ((s + t) / 2) ** 2
            init, apply = family(n)
            before = init(jax.random.key(7))
            after = train_step(apply, before, n, replace(h, optimizer=method))
            moved = float(jnp.mean((after["hidden"] - before["hidden"]) ** 2))
            with self.subTest(recipe=name, stages=len(method.b)):
                self.assertAlmostEqual(moved, float(limit), delta=5e-5)

    def test_diagnostics_do_not_contradict_theorems(self):
        """Audit findings. A network that only moves a factor across the hidden layer is
        the bounded neural tangent one. A zero sample moves no features."""
        def family(n):
            return neural_tangent(n)[0], lambda p, x: p["readout"] @ (p["hidden"] @ x * jnp.sqrt(n)) / n

        h = EXAMPLES["neural_tangent"][1]
        moved = replace(h, weights={"hidden": Weight(rate_exponent=0),
                                    "readout": Weight(rate_exponent=0)})
        report = verdicts(certify(adapt(family, moved)))
        self.assertEqual(report["explosion"], ("unknown", "unknown"))
        self.assertEqual(report["stable_initialization"], ("fails", "proved"))
        family, h = EXAMPLES["deep_relu"]
        for sample in ({"input": [0, 0, 0]}, {"target": [0, 0]}):
            report = verdicts(certify(adapt(family, replace(h, **sample))))
            self.assertEqual(report["feature_learning"], ("unknown", "unknown"))
            self.assertEqual(report["residual_factor"], ("unknown", "unknown"))
        # On a zero input no weight moves, so the output cannot explode.
        family, h = EXAMPLES["standard"]
        self.assertEqual(verdicts(certify(adapt(family, replace(h, input=[0]))))["explosion"],
                         ("unknown", "unknown"))

    def test_deep_chains_certify(self):
        setup = adapt(*EXAMPLES["deep_relu"])
        first, middle, last = setup.layers
        deep = certify(replace(setup, layers=(first,) + 150 * (middle,) + (last,)))
        self.assertEqual(verdicts(deep)["stable_initialization"], ("holds", "proved"))

    def test_unstable_initialization_is_refuted(self):
        """Explosion is about the output. A growing hidden layer alone does not show it."""
        h = EXAMPLES["deep_relu"][1]
        for factors, weights, explosion in (
                (lambda n: (1, jnp.sqrt(n), 1), {"1": Weight(rate_exponent=0)},
                 ("unknown", "unknown")),
                (lambda n: (1, 1, n), {"2": Weight(rate_exponent=-2)}, ("holds", "diagnostic"))):
            def family(n):
                init, apply = deep_relu(n)
                return lambda key: [w * s for w, s in zip(init(key), factors(n))], apply

            report = certify(adapt(family, replace(h, weights={**h.weights, **weights})))
            self.assertEqual(verdicts(report)["explosion"], explosion)
            # A growing output also makes the initialization unstable, by the same theorem.
            self.assertEqual(verdicts(report)["stable_initialization"], ("fails", "proved"))


if __name__ == "__main__":
    unittest.main()
