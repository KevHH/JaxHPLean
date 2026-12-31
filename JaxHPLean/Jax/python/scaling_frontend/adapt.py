"""From a JAX function to the dense-chain IR, read symbolically.

`adapt(family, hyperparameters)` calls `family(n)` once, inside one trace, with the width n
a symbolic dimension of `jax.export`. The trace runs `init(key)` and then `apply(params, x)`.
Each equation of the trace maps to one element of the IR, every power of n is read
exactly as a rational number, and anything outside the grammar is rejected with a reason.
Nothing is sampled and nothing is compared numerically.

While the trace runs, the user's code may not compare or convert n: Python decisions on the
width are not in the trace, so they are rejected even if the code catches the error.

Trusted: JAX's tracing; that JAX's own `jax.random.normal`, recorded here as one primitive
while `init` is traced, draws independent standard Gaussians in float32 or float64; floating
point, read as exact arithmetic on the values of its constants. What a valid chain is, which
recipe it follows and what is true of it are decided by Lean, not here.
"""
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
import json
import math
import operator
from pathlib import Path
import sys

import jax
from jax._src import random as _jax_random
import jax.numpy as jnp
from jax.extend.core import Literal, Primitive
import numpy as np

from .declare import Hyperparameters
from .optimizer import sample_arrays, weight_path

REQUIREMENTS = Path(__file__).resolve().parents[1] / "requirements.txt"
PINNED_JAX = next(line.removeprefix("jax==") for line in REQUIREMENTS.read_text().splitlines()
                  if line.startswith("jax=="))
WIDTH = "n"
INLINED = {"jit": "jaxpr", "pjit": "jaxpr", "custom_jvp_call": "call_jaxpr",
           "custom_vjp_call": "call_jaxpr"}  # a custom rule is ignored: only its primal is read
SAME = ("broadcast_in_dim", "reshape", "squeeze", "copy")  # a constant array stays one value
SUPPORTED = ("matrix-vector products, multiplication and division by width factors, "
             "transposes and ReLU, written jax.nn.relu(h) or jnp.maximum(h, 0)")
DRAW = ("The only random draw is jax.random.normal(key, shape[, dtype]), looked up on the "
        "module jax.random when init runs, with a key from jax.random.split of the init key")
RANDOM = (". A raw uint32 key, jax.random.fold_in, jax.random.key inside init, uniform, "
          "truncated normal and orthogonal draws, jax.nn.initializers, and a normal bound by "
          "`from jax.random import normal` before adapt runs are outside the language")
SYMBOLIC = ("The width n is traced as a symbol, not a number: write jnp.sqrt(n) and 1 / n, and "
            "avoid code that needs its value, such as range(n), int(n), float(n), "
            "math.sqrt(n) or `if n > 100`")
POWERS = "Write jnp.sqrt(n) for the root of the width, and 1 / n or 1 / jnp.sqrt(n), not n ** -1"
BRANCH = ("One trace stands for every width, so the code may not test, compare or convert n in "
          "Python: no if, range(n), int(n), float(n), math functions or comparisons on n")
INTEGER = ("JAX integers have 32 bits and wrap around, so jnp.asarray(n) ** 3 is wrong from "
           "n = 1291 on: compute with n in Python, as in n ** 3, or with floats, as in "
           "jnp.sqrt(n) ** 6")
_JAX_NORMAL = _jax_random.normal  # the function jax.random.normal must be
DRAW_DTYPES = (np.dtype(np.float32), np.dtype(np.float64))
CONTAINERS = (dict, list, tuple)
_COMPARISONS = {"__eq__": "==", "__ne__": "!=", "__lt__": "<", "__le__": "<=", "__gt__": ">",
                "__ge__": ">="}
_CONVERSIONS = {"__bool__": "bool", "__int__": "int", "__float__": "float",
                "__index__": "operator.index"}


@dataclass(frozen=True)
class Layer:
    """One layer of the IR. Exponents are twice the power of the width."""
    input: int | str
    output: int | str
    activation: str
    forward: int
    init_std: int
    rate_exponent: int


@dataclass(frozen=True)
class Setup:
    """A network read from its trace, with its declaration."""
    layers: tuple[Layer, ...]
    hyperparameters: Hyperparameters

    def manifest(self):
        """Lean input only. We accept the half-squared loss and matrix storage conventions
        without checking the user's training loop or storage intent. The trace supplies the
        effective layer order and orientation, with no storage metadata in the manifest.
        """
        h = self.hyperparameters
        text = lambda qs: [str(q) for q in qs]
        return {"schema": 2, "initialization": "independent_centered_gaussian",
                "loss": "sum_half_squared_error", "layers": [asdict(l) for l in self.layers],
                "optimizer": {"method": "explicit_runge_kutta",
                              "a": [text(row) for row in h.optimizer.a], "b": text(h.optimizer.b)},
                "learning_rate": str(h.learning_rate),
                "repeated_sample": {"input": text(h.input), "target": text(h.target)}}

    def to_json(self):
        return json.dumps(self.manifest(), sort_keys=True, indent=2) + "\n"


# Two front-end primitives. Neither is ever evaluated: they exist only in the trace.
_normal_p = Primitive("jax_random_normal")
_normal_p.def_abstract_eval(lambda key, *, shape, dtype: jax.core.ShapedArray(shape, dtype))
_weight_p = Primitive("weight")  # marks a leaf of init's output, between init and apply
_weight_p.def_abstract_eval(lambda value, *, path: value)


def _reject(state, message):
    """A rejection found while the user's code runs. It is kept in `state`, so the network is
    rejected even if its code catches the error."""
    error = ValueError(message)
    state.setdefault("rejection", error)
    return error


def _recorder(state):
    def normal(key, shape=(), dtype=None, *, out_sharding=None):
        """Stands for jax.random.normal while the network is traced: one equation with the
        key, shape and dtype of the call."""
        dtype = jax.dtypes.canonicalize_dtype(float if dtype is None else dtype)
        if dtype not in DRAW_DTYPES or out_sharding is not None:
            raise _reject(state, f"jax.random.normal is accepted with dtype float32 or float64 "
                          f"and no out_sharding, not dtype={dtype} and out_sharding={out_sharding}"
                          ": a draw in fewer bits is not a standard Gaussian")
        shape = tuple(d if jax.export.is_symbolic_dim(d) else operator.index(d) for d in shape)
        return _normal_p.bind(key, shape=shape, dtype=dtype)
    return normal


def _from_jax(frame):
    """Whether a Python frame runs JAX's own code (or this reader's), not the user's."""
    return frame.f_globals.get("__name__", "").partition(".")[0] in ("jax", "jaxlib", __package__)


def _absent(name):
    """What the width class does without the method `name`, for JAX's own callers."""
    def method(self, *_):
        if name == "__bool__":
            return True
        raise TypeError(f"float() argument must be a string or a real number, not "
                        f"'{type(self).__name__}'" if name == "__float__" else
                        f"'{type(self).__name__}' object cannot be interpreted as an integer")
    return method


@contextmanager
def _width_guard(cls, state):
    """While the network is traced, a comparison or conversion of a width expression is a
    rejection when the user's code asks for it. JAX's own shape checks keep working."""
    saved = {name: cls.__dict__.get(name) for name in (*_COMPARISONS, *_CONVERSIONS)}

    def guarded(name, original):
        def method(self, *other):
            frame = sys._getframe(1)
            if _from_jax(frame):
                return original(self, *other)
            asked = (f"{self} {_COMPARISONS[name]} {other[0]}" if other
                     else f"{_CONVERSIONS[name]}({self})")
            raise _reject(state, f"the network branches on the width: {asked} at "
                          f"{Path(frame.f_code.co_filename).name}:{frame.f_lineno}, in "
                          f"{state['stage']}. {BRANCH}")
        return method

    for name, original in saved.items():
        setattr(cls, name, guarded(name, original or _absent(name)))
    try:
        yield
    finally:
        for name, original in saved.items():
            if original is None:
                delattr(cls, name)
            else:
                setattr(cls, name, original)


def _containers(tree, state, path=""):
    """The parameters are nested dicts, lists and tuples of arrays: apply is read on the
    parameters rebuilt from their leaves, and only these rebuild their leaves unchanged."""
    if type(tree) in CONTAINERS:
        for k, v in (tree.items() if type(tree) is dict else enumerate(tree)):
            _containers(v, state, f"{path}[{k!r}]")
    elif not jax.tree_util.all_leaves([tree]):
        raise _reject(state, f"init returns a {type(tree).__name__} at params{path}: the "
                      "parameters may contain only dicts, lists and tuples of arrays")


# Values met while reading a trace.

@dataclass(frozen=True)
class _Factor:
    """A scalar, or an array with all entries equal, of value constant * n**power exactly."""
    constant: Fraction
    power: Fraction = Fraction(0)

    def __mul__(self, other):
        return _Factor(self.constant * other.constant, self.power + other.power)

    def __pow__(self, k):
        return _Factor(self.constant ** k, self.power * k)

    def __str__(self):
        if not self.power:
            return str(self.constant)
        width = f"n^{self.power}"
        return width if self.constant == 1 else f"{self.constant} * {width}"


ONE = _Factor(Fraction(1))


@dataclass(frozen=True)
class _Opaque:
    """A constant that is not a width factor."""
    description: str


@dataclass(frozen=True)
class _Key:
    """A key: () is the init key, (i,) key i of its split, (i, j) key j of the split of that."""
    path: tuple


@dataclass(frozen=True)
class _Keys:
    """The keys returned by jax.random.split, or one of them before its axis is squeezed."""
    path: tuple
    count: int


@dataclass(frozen=True)
class _Draw:
    """jax.random.normal at a key, times a factor."""
    key: tuple
    shape: tuple
    factor: _Factor = ONE


@dataclass(frozen=True)
class _Matrix:
    path: str
    shape: tuple
    factor: _Factor = ONE
    transposed: bool = False


@dataclass(frozen=True)
class _Step:
    path: str
    input: int | str
    output: int | str
    factor: _Factor
    transposed: bool  # the parameter is stored in (input, output) order
    activation: str = "identity"


@dataclass(frozen=True)
class _Signal:
    """The input after `steps`, times `pending`. A factor that follows an activation
    waits in `pending` and is credited to the next weight."""
    steps: tuple = ()
    pending: _Factor = ONE

    def scaled(self, f):
        if self.steps and self.steps[-1].activation == "identity":
            last = self.steps[-1]
            return replace(self, steps=self.steps[:-1] + (replace(last, factor=last.factor * f),))
        return replace(self, pending=self.pending * f)


def _key_name(path):
    name = "key"
    for i in path:
        name = f"split({name})[{i}]"
    return f"the key {name}" if path else "the init key"


def _constant(value):
    """A width factor if all entries of `value` are one finite real number."""
    try:
        entries = np.asarray(value)
    except TypeError:  # a key array
        return _Opaque("a constant key")
    if entries.dtype.kind in "iuf" and entries.size and (entries == entries.flat[0]).all():
        first = entries.flat[0].item()
        if math.isfinite(first):
            return _Factor(Fraction(first))
    return _Opaque(f"a constant array of shape {entries.shape}")


def _dimension(dim, width):
    """A dimension as constant * n**k. jax.export keeps polynomials in a normal form: read
    its one term, then confirm it by JAX's (sound when true) equality."""
    if not jax.export.is_symbolic_dim(dim):
        return _Factor(Fraction(dim))
    try:
        (term, coefficient), = dim._sorted_terms
        (factor, power), = term._factors
    except ValueError:
        factor = None
    if factor is None or dim != coefficient * width ** power:
        raise ValueError(f"the width expression {dim} is not a constant times a power of n")
    return _Factor(Fraction(coefficient), Fraction(power))


def _sqrt(f):
    c = f.constant
    roots = [math.isqrt(q) for q in (c.numerator, c.denominator)] if c >= 0 else []
    if not roots or roots[0] ** 2 != c.numerator or roots[1] ** 2 != c.denominator:
        raise ValueError(f"the square root of {c} is not rational, so jnp.sqrt({f}) is not a "
                         "rational constant times a power of n")
    return _Factor(Fraction(*roots), f.power / 2)


def _random_operations(jaxpr):
    """The random primitives anywhere in a trace, other than jax.random.split."""
    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        if (name.startswith("random_") or name == "threefry2x32") and name != "random_split":
            yield name
        for nested in jax.core.jaxprs_in_params(eqn.params):
            yield from _random_operations(nested)


def _unsupported(name, values):
    if any(isinstance(v, (_Draw, _Key, _Keys)) for v in values):
        hint = "A weight must be one draw of jax.random.normal times a width factor"
    else:
        hint = f"A network may use {SUPPORTED}"
        hint += ". Biases and skip connections are not supported yet" if name == "add" else ""
    return ValueError(f"unsupported JAX operation {name!r}. {hint}.")


def _factor_rule(eqn, values):
    """Arithmetic on width factors and constants, exactly. Integers would wrap around, so
    arithmetic and casts must give floats."""
    name, params = eqn.primitive.name, eqn.params
    if name in SAME:
        return values[0]
    if name == "convert_element_type" and (
            jnp.issubdtype(params["new_dtype"], jnp.floating)
            or params["new_dtype"] == eqn.invars[0].aval.dtype):
        return values[0]
    dtype = eqn.outvars[0].aval.dtype
    if (name in ("convert_element_type", "mul", "div", "integer_pow")
            and not jnp.issubdtype(dtype, jnp.floating)):
        raise ValueError(f"integer arithmetic on the width: {name} gives {dtype}. {INTEGER}")
    if name == "mul":
        return values[0] * values[1]
    if (name == "div" and jnp.issubdtype(eqn.outvars[0].aval.dtype, jnp.floating)
            and values[1].constant):
        return values[0] * values[1] ** -1
    if name == "sqrt":
        return _sqrt(values[0])
    if name == "integer_pow" and (values[0].constant or params["y"] >= 0):
        return values[0] ** params["y"]
    raise _unsupported(name, values)


def _product(a, b, dimension_numbers):
    (contract_a, contract_b), batch = dimension_numbers
    if isinstance(a, _Signal):
        a, b, contract_a, contract_b = b, a, contract_b, contract_a
    if isinstance(a, _Draw):
        raise ValueError("apply multiplies by a random draw that is not one of the weights")
    if not (isinstance(a, _Matrix) and isinstance(b, _Signal)) or any(batch):
        raise ValueError("a product must multiply one weight matrix by the signal of one sample")
    if len(a.shape) != 2 or len(contract_a) != 1 or len(contract_b) != 1:
        raise ValueError(f"weight {a.path!r} must be a matrix")
    if any(step.path == a.path for step in b.steps):
        raise ValueError(f"weight {a.path!r} is used twice")
    axis = contract_a[0]
    return _Signal(b.steps + (_Step(a.path, a.shape[axis], a.shape[1 - axis], a.factor * b.pending,
                                    a.transposed != (axis == 0)),))


class _Reader:
    """Interpret the trace on keys, draws, weights, the signal and width factors."""

    def __init__(self, width):
        self.width = width
        self.used_keys = {}  # key path -> "draw" or "split"
        self.weights = {}  # path -> the draw it starts from

    def walk(self, closed, arguments):
        jaxpr = closed.jaxpr
        env = dict(zip(jaxpr.constvars, map(_constant, closed.consts)))
        env |= dict(zip(jaxpr.invars, arguments))
        read = lambda v: _constant(v.val) if isinstance(v, Literal) else env[v]
        for eqn in jaxpr.eqns:
            values = [read(v) for v in eqn.invars]
            name = eqn.primitive.name
            if name in INLINED:
                out = self.walk(eqn.params[INLINED[name]], values)
            else:
                out = [self.apply(eqn, values)]
            env.update(zip(eqn.outvars, out))
        return [read(v) for v in jaxpr.outvars]

    def use(self, key, how):
        """A key may be split any number of times, with the same result, or drawn from once."""
        if self.used_keys.get(key.path, how) != how or how == "draw" and key.path in self.used_keys:
            raise ValueError(f"{_key_name(key.path)} is used twice: give every draw its "
                             "own key from jax.random.split")
        self.used_keys[key.path] = how

    def size(self, dim, path):
        if not jax.export.is_symbolic_dim(dim):
            return int(dim)
        if dim == self.width:
            return WIDTH
        raise ValueError(f"weight {path!r} has a side of size {dim}: a hidden size must be "
                         "exactly n, and an input or output size a fixed integer")

    def apply(self, eqn, values):
        name, params = eqn.primitive.name, eqn.params
        kinds = tuple(map(type, values))
        if eqn.primitive is _normal_p:
            key, = values
            if not isinstance(key, _Key) or not key.path:
                what = "the init key itself" if isinstance(key, _Key) else "a key it cannot read"
                raise ValueError(f"jax.random.normal is called with {what}. {DRAW}{RANDOM}.")
            self.use(key, "draw")
            return _Draw(key.path, params["shape"])
        if eqn.primitive is _weight_p:
            return self.weight(values[0], params["path"])
        if name == "dim_as_value":
            return _dimension(params["dim"], self.width)
        if values and all(k is _Factor for k in kinds):
            return _factor_rule(eqn, values)
        if name == "random_split" and kinds == (_Key,):
            if len(params["shape"]) != 1 or jax.export.is_symbolic_dim(params["shape"][0]):
                raise ValueError(f"jax.random.split with shape {params['shape']}: split a key "
                                 "into a fixed number of keys, jax.random.split(key, k)")
            self.use(values[0], "split")
            return _Keys(values[0].path, params["shape"][0])
        if (name == "slice" and kinds == (_Keys,) and values[0].count
                and params["strides"] in (None, (1,))
                and params["limit_indices"][0] == params["start_indices"][0] + 1):
            return _Keys(values[0].path + (params["start_indices"][0],), 0)
        if (name == "squeeze" and kinds == (_Keys,) and not values[0].count
                and params["dimensions"] == (0,)):
            return _Key(values[0].path)
        if name == "dot_general":
            return _product(*values, params["dimension_numbers"])
        if (name == "convert_element_type" and kinds[0] in (_Signal, _Matrix, _Draw)
                and jnp.issubdtype(params["new_dtype"], jnp.floating)):
            return values[0]
        if name == "transpose" and kinds[0] in (_Matrix, _Draw) and params["permutation"] == (1, 0):
            m = values[0]
            flip = {"transposed": not m.transposed} if kinds[0] is _Matrix else {}
            return replace(m, shape=m.shape[::-1], **flip)
        if name in ("mul", "div"):
            if name == "mul" and kinds[0] is _Factor:
                values, kinds = values[::-1], kinds[::-1]
            v, f = values
            if kinds[1] is _Factor and kinds[0] in (_Signal, _Matrix, _Draw):
                if f.constant <= 0:
                    raise ValueError("a multiplier or divisor must be positive")
                f = f ** -1 if name == "div" else f
                return v.scaled(f) if kinds[0] is _Signal else replace(v, factor=v.factor * f)
        zeros = [k is _Factor and v.constant == 0 for k, v in zip(kinds, values)]
        if name == "max" and any(zeros):
            signal = values[1 - zeros.index(True)]
            if isinstance(signal, _Signal) and signal.steps and signal.steps[-1].activation == "identity":
                return replace(signal, steps=signal.steps[:-1]
                               + (replace(signal.steps[-1], activation="relu"),))
            raise ValueError("ReLU must follow a weight matrix")
        raise _unsupported(name, values)

    def weight(self, value, path):
        """A leaf of init's output: one draw times a width factor."""
        if not isinstance(value, _Draw):
            what = ("the signal" if isinstance(value, _Signal) else f"the constant {value}"
                    if isinstance(value, _Factor) else getattr(value, "description", str(value)))
            raise ValueError(f"weight {path!r} is not a draw of jax.random.normal times a width "
                             f"factor, but {what}. {DRAW}.")
        if path in self.weights:
            raise ValueError("two weights have the same declaration path")
        if same := [p for p, d in self.weights.items() if d.key == value.key]:
            raise ValueError(f"the weights {same[0]!r} and {path!r} are the same draw")
        if len(value.shape) != 2:
            raise ValueError(f"weight {path!r} must be a matrix, not of shape {value.shape}")
        self.weights[path] = value
        return _Matrix(path, tuple(self.size(d, path) for d in value.shape))


def _exponent(factor, what, rule):
    """Twice the power of n of a factor whose constant is one."""
    if factor.constant != 1:
        raise ValueError(f"{what} {factor}, but the IR allows only a power of n: {rule}")
    if (2 * factor.power).denominator != 1:
        raise ValueError(f"{what} {factor}: a power of n must be a multiple of 1/2")
    return int(2 * factor.power)


def _failure(stage, error):
    text = (str(error).strip().splitlines() or [""])[0].rstrip(".")
    hints = [f"{stage} cannot be traced with a symbolic width n: {type(error).__name__}: {text}"]
    if "powers" in text or "sequence by non-int" in text:
        hints.append(POWERS)
    elif "symbolic" in text.lower() or "_DimExpr" in text:
        hints.append(SYMBOLIC)
    if stage == "init(key)":
        hints.append(DRAW)
    return ". ".join(hints) + "."


def _read(family, width, x, found):
    """Trace family(n), init and apply in one trace, and read it. Returns the signal, the
    weights' draws and the output shape. `found["sizes"]` gets the fixed sides of the weights."""
    state = {"stage": "family(n)"}

    def program(key, x):
        init, apply = family(width)
        state["stage"] = "init(key)"
        params = init(key)
        _containers(params, state)
        leaves, tree = jax.tree_util.tree_flatten_with_path(params)
        found["sizes"] = {d for _, leaf in leaves for d in jnp.shape(leaf)
                          if not jax.export.is_symbolic_dim(d)}
        params = tree.unflatten([_weight_p.bind(leaf, path=weight_path(p)) for p, leaf in leaves])
        state["stage"] = f"apply(params, x) on an input of size {x.shape[0]}"
        out = apply(params, x)
        found["output"] = jax.tree_util.tree_structure(out)
        return jax.tree_util.tree_leaves(out)

    original = jax.random.normal
    if original is not _JAX_NORMAL:
        raise ValueError(f"jax.random.normal is {original!r}, not JAX's own function: the reader "
                         "trusts only the jax.random.normal of JAX, so it must not be replaced")
    jax.random.normal = _recorder(state)
    try:
        with _width_guard(type(width), state):
            closed = jax.make_jaxpr(program)(jax.eval_shape(lambda: jax.random.key(0)), x)
    except Exception as e:  # any failure of the user's code or of JAX while tracing
        if "rejection" not in state:
            raise ValueError(_failure(state["stage"], e)) from e
    finally:
        jax.random.normal = original
        # A jitted function of the user's, traced here, would keep the recorder in JAX's cache
        # and fail when it runs for real.
        jax.clear_caches()
    if "rejection" in state:  # raised in the user's code, which may have caught it
        raise state["rejection"]
    if name := next(_random_operations(closed.jaxpr), None):
        raise ValueError(f"unsupported random operation {name!r}. {DRAW}{RANDOM}.")
    reader = _Reader(width)
    out = reader.walk(closed, [_Key(()), _Signal()])
    # make_jaxpr flattens the output: a vector in a tuple, list or dict is also one variable.
    if (found["output"] != jax.tree_util.tree_structure(0) or not isinstance(out[0], _Signal)
            or out[0].pending != ONE or out[0].steps and out[0].steps[-1].activation != "identity"):
        raise ValueError("the network must return one vector, the output of a linear last layer")
    return out[0], reader.weights, closed.out_avals[0].shape


def _reads(family, width, size, dtype):
    """Whether the network is read on an input of this size."""
    try:
        _read(family, width, jax.ShapeDtypeStruct((size,), dtype), {})
    except ValueError:
        return False
    return True


def adapt(family, hyperparameters):
    """Read the user's network symbolically and attach the declaration.

    `family(n)` returns `(init, apply)` at width n: `init(key)` gives the weight matrices in
    any pytree, and `apply(params, x)` maps one input vector to one output vector. It is
    called once, inside one trace, with n a symbolic dimension. Raises ValueError, naming
    the construct, on anything outside the language.
    """
    if jax.__version__ != PINNED_JAX:
        raise ValueError(f"JAX {jax.__version__} is installed, but the reader requires "
                         f"JAX {PINNED_JAX} from {REQUIREMENTS.name}")
    x, y = sample_arrays(hyperparameters)
    width, = jax.export.symbolic_shape(WIDTH)
    found = {"sizes": set()}
    try:
        signal, draws, output = _read(family, width, jax.ShapeDtypeStruct(x.shape, x.dtype), found)
    except ValueError as e:
        # Only a trace shows the input size: jnp.einsum even broadcasts an input of size one.
        # If the network reads at exactly one other fixed side of its weights, the sample is
        # the problem.
        sizes = [s for s in sorted(found["sizes"] - {x.size}) if _reads(family, width, s, x.dtype)]
        if len(sizes) != 1:
            raise
        raise ValueError(f"the sample input has size {x.size}, but the network takes an input "
                         f"of size {sizes[0]}") from e
    steps = signal.steps
    if unused := sorted(set(draws) - {step.path for step in steps}):
        raise ValueError(f"the output does not depend on the weights {unused}")
    if not steps:
        raise ValueError("the chain has no weight matrix")
    if output != y.shape:
        raise ValueError(f"the sample target has size {y.size}, but the network returns an output "
                         f"of size {output[0] if len(output) == 1 else output}")
    weights = hyperparameters.weights
    if set(weights) != {s.path for s in steps}:
        raise ValueError(f"the declaration names the weights {sorted(weights)}, but the network "
                         f"uses {sorted(s.path for s in steps)}")
    rules = ("constant factors must cancel within the factors credited to one weight, and each "
             "float counts as its exact binary value, so * (1 / 3) does not cancel * 3",
             "multiply jax.random.normal(key, shape) by powers of jnp.sqrt(n) only")
    return Setup(tuple(
        Layer(s.input, s.output, s.activation,
              _exponent(s.factor, f"the code multiplies weight {s.path!r} by", rules[0]),
              _exponent(draws[s.path].factor, f"weight {s.path!r} starts with standard deviation",
                        rules[1]),
              weights[s.path].rate_exponent) for s in steps), hyperparameters)
