"""Exercise Lean on fresh declarations and compare against independent exact arithmetic."""
import json
import random
import re
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import jax
import jax.numpy as jnp

from scaling_frontend import HEUN, RK4, SGD, Hyperparameters, RungeKutta, Weight, adapt, certify
from scaling_frontend.certify import ROOT, run_certifier


@dataclass(frozen=True)
class Exponents:
    """The width exponents of one weight, each twice the power of n. The code below applies
    init_std and forward; only rate_exponent is declared."""
    rate_exponent: int
    init_std: int = 0
    forward: int = 0


def scalar(first, last, method, *, relu=False, rate="3/7", x=1, y=-2):
    """Build the two-layer family with the specified initial scales and forward powers."""
    root = lambda n, k: jnp.sqrt(n) ** k  # √n^k in the grammar of the reader

    def family(n):
        def init(key):
            a, b = jax.random.split(key)
            return {"u": jax.random.normal(a, (n, 1)) * root(n, first.init_std),
                    "v": jax.random.normal(b, (1, n)) * root(n, last.init_std)}

        def apply(p, data):
            h = (p["u"] @ data) * root(n, first.forward)
            if relu:
                h = jax.nn.relu(h)
            return (p["v"] @ h) * root(n, last.forward)

        return init, apply

    weights = {"u": Weight(rate_exponent=first.rate_exponent),
               "v": Weight(rate_exponent=last.rate_exponent)}
    return adapt(family, Hyperparameters(weights=weights, learning_rate=rate,
                                         input=[x], target=[y], optimizer=method))


def stability(method, z):
    """Compute 1 + z bᵀ(I − zA)⁻¹𝟙 by the finite geometric series for strictly triangular A."""
    power = [Fraction(1)] * len(method.b)
    result = Fraction(1)
    for degree in range(1, len(method.b) + 1):
        result += z ** degree * sum(b * p for b, p in zip(method.b, power, strict=True))
        power = [sum(a * p for a, p in zip(row, power)) for row in method.a]
    return result


class LeanSideTests(unittest.TestCase):
    def test_conventions(self):
        run = subprocess.run(["lake", "exe", "scaling-certify", "--conventions"],
                             cwd=ROOT, check=True, capture_output=True, text=True)
        conventions = json.loads(run.stdout)
        presets = {"euler": SGD, "heun": HEUN, "rk4": RK4}
        self.assertEqual(set(conventions["tableaus"]), set(presets))
        for name, method in presets.items():
            setup = scalar(Exponents(rate_exponent=2), Exponents(init_std=-2, rate_exponent=-2),
                           method, relu=True)
            doc = setup.manifest()
            for key in ("schema", "initialization", "loss"):
                self.assertEqual(conventions[key], doc[key])
            self.assertEqual(conventions["method"], doc["optimizer"]["method"])
            self.assertEqual(conventions["tableaus"][name], doc["optimizer"])
            self.assertEqual(conventions["width"], doc["layers"][0]["output"])
            self.assertCountEqual(conventions["activations"],
                                  [layer["activation"] for layer in doc["layers"]])

    def test_duplicate_keys(self):
        doc = scalar(Exponents(rate_exponent=0), Exponents(init_std=-1, rate_exponent=0), SGD)
        text = json.dumps(doc.manifest(), sort_keys=True)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "duplicate.json"
            for key, other in [("schema", "9"), ("forward", "9"),
                               ("method", '"other"'), ("target", '["9"]')]:
                escaped = f'"\\u{ord(key[0]):04x}{key[1:]}": {other}'
                field = re.search(rf'"{key}": (?:\[.*?\]|".*?"|-?\d+)', text)[0]
                for pair in ((field, escaped), (escaped, field)):
                    with self.subTest(pair=pair):
                        path.write_text(text.replace(field, ", ".join(pair), 1))
                        run = run_certifier(path, Path(folder) / "report.json")
                        self.assertEqual(run.returncode, 2, run.stderr)
                        self.assertIn(f"duplicate key {key}", run.stderr)

    def test_unused_stages(self):
        padded = RungeKutta(((), (0,), (1, -1), (0, 0, 2)), (0, 1, 0, 0))
        # Same order and weight sum as SGD, but the update uses an intermediate slope.
        active = RungeKutta(((), (1,)), (0, 1))
        for relu, constraint in [(False, "explosion"), (True, "feature_learning")]:
            first = Exponents(rate_exponent=2 if relu else 0)
            last = Exponents(init_std=-2, rate_exponent=-2) if relu else Exponents(
                init_std=-1, rate_exponent=0)
            for method in (SGD, padded, active):
                with self.subTest(relu=relu, method=method):
                    report = certify(scalar(first, last, method, relu=relu))
                    item = next(v for v in report["verdicts"] if v["constraint"] == constraint)
                    self.assertEqual(item["status"], "diagnostic" if method == active else "proved")
                    self.assertEqual(item["verdict"], "holds")

    def test_repeated_relu_stage(self):
        method = RungeKutta(((), (0,)), (Fraction(1, 3), Fraction(2, 3)))
        setup = scalar(Exponents(forward=1, init_std=-1, rate_exponent=0),
                       Exponents(init_std=-2, rate_exponent=-2), method, relu=True,
                       rate="1/10", x=1, y="7/9")
        report = certify(setup)
        feature = next(v for v in report["verdicts"] if v["constraint"] == "feature_learning")
        # relu_features_move_iff at input one requires a nonzero rate and target.
        self.assertEqual((feature["status"], feature["verdict"]), ("proved", "holds"))

    def test_scalar_bridge(self):
        for shift in (0, 1):
            first = Exponents(forward=shift, init_std=-shift, rate_exponent=2 - 2 * shift)
            last = Exponents(forward=-shift, init_std=shift - 2, rate_exponent=2 * shift - 2)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "certificate.lean"
                report = certify(scalar(first, last, HEUN), path)
                source = path.read_text()
                names = {d["name"] for d in report["declarations"]}
                self.assertIn("mean_square_checked", names)
                self.assertIn("scalar_checked", names)
                self.assertEqual("follows_checked" in names, shift == 0)
                self.assertEqual("follows_checked.isScalar_of_network" in source, shift == 0)
                self.assertIn("maximal_update_holds", names)

    def test_zero_residual(self):
        """A first-step fit and an identically zero residual both admit factor zero."""
        sys.path.insert(0, str(ROOT / "scripts"))
        from verify_fc import audit_certificate, run

        # Dense.residual_factor_allows_features proves the factor for this maximal update.
        oneshot = scalar(Exponents(rate_exponent=2), Exponents(init_std=-2, rate_exponent=-2),
                         SGD, rate="1/2", x=1, y=1)
        # Every bias-free layer maps zero to zero, independently of its trained weights.
        origin = scalar(Exponents(rate_exponent=0), Exponents(forward=-1, rate_exponent=0),
                        SGD, rate="9/4", x=0, y=0)
        for name, setup in [("oneshot", oneshot), ("origin", origin)]:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / f"{name}.lean"
                report = certify(setup, path)
                items = {v["constraint"]: v for v in report["verdicts"]}
                for key in ("residual_factor", "step_size_stability"):
                    self.assertEqual(items[key]["status"], "proved")
                    self.assertEqual(items[key]["verdict"], "holds")
                    self.assertEqual(items[key]["factor"], "0")
                audit_certificate(report, path, run("lake", "env", "lean", str(path)))
                if name == "origin":
                    # Every factor works at the origin. Only the literal zero is in the inventory.
                    changed = path.read_text().replace("rate sample 0 :=", "rate sample (1 / 2) :=")
                    path.write_text(changed.replace("rate).1 0", "rate).1 (1 / 2)"))
                    replay = run("lake", "env", "lean", str(path))
                    error = "Wrong declaration kind or proposition for residual_factor_holds"
                    with self.assertRaisesRegex(RuntimeError, error):
                        audit_certificate(report, path, replay)

    def test_exact_factors(self):
        rng = random.Random(20261229)

        def coefficient():
            return Fraction(rng.randint(-4, 4), rng.randint(1, 5))

        for size in range(2, 6):
            method = RungeKutta([[coefficient() for _ in range(i)] for i in range(size)],
                                [coefficient() for _ in range(size)])
            rate = Fraction(rng.randint(1, 7), rng.randint(1, 9))
            x = Fraction(-rng.randint(1, 5), rng.randint(1, 7))
            # NT and two off-recipe models with zero and one surviving coefficients.
            for first, last in [(Exponents(rate_exponent=0), Exponents(forward=-1, rate_exponent=0)),
                                (Exponents(rate_exponent=1), Exponents(init_std=-2, rate_exponent=-3)),
                                (Exponents(rate_exponent=2), Exponents(init_std=-2, rate_exponent=-3))]:
                with self.subTest(size=size, first=first, last=last), \
                        tempfile.TemporaryDirectory() as folder:
                    setup = scalar(first, last, method, rate=rate, x=x, y=rng.randint(1, 5))
                    h = setup.hyperparameters
                    powers = (2 * (1 + last.forward + last.init_std) + first.rate_exponent,
                              2 * (1 + last.forward) + last.rate_exponent)
                    z = -powers.count(0) * h.learning_rate * h.input[0] ** 2
                    expected = stability(h.optimizer, z)
                    path = Path(folder) / "factor.lean"
                    report = certify(setup, path)
                    literal = re.search(r"def residualFactor : ℚ := (\S+)", path.read_text())[1]
                    self.assertEqual(Fraction(literal), expected)
                    items = {v["constraint"]: v for v in report["verdicts"]}
                    self.assertEqual(items["residual_factor"]["status"], "proved")
                    self.assertEqual({k for k, v in items.items() if "factor" in v},
                                     {"residual_factor", "step_size_stability"})
                    for key in ("residual_factor", "step_size_stability"):
                        self.assertEqual(items[key]["factor"], literal)
                    step = items["step_size_stability"]
                    self.assertEqual(step["status"], "proved")
                    self.assertEqual(step["verdict"], "holds" if abs(expected) < 1 else "fails")
                    if last.init_std == -2:
                        for recipe in ("standard", "maximal_update", "neural_tangent"):
                            self.assertEqual(items[recipe]["verdict"], "fails")
