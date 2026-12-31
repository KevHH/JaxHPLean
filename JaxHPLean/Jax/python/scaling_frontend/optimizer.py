"""The training step that the theorems are about, for the user's own function."""
import math
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np


def weight_path(path):
    """The declaration key of a pytree leaf, such as layers/0."""
    return jax.tree_util.keystr(path, simple=True, separator="/")


def sample_arrays(h):
    """Round the exact sample to JAX precision, rejecting overflow and loss to zero."""
    dtype = jnp.asarray(0.).dtype
    arrays = []
    for name, values in (("input", h.input), ("target", h.target)):
        try:
            with np.errstate(over="ignore"):
                array = np.array([float(q) for q in values], dtype=dtype)
        except OverflowError as e:
            raise ValueError(f"sample {name} overflows {dtype}") from e
        for i, (q, value) in enumerate(zip(values, array)):
            if not np.isfinite(value) or (q and abs(value) < np.finfo(dtype).tiny):
                raise ValueError(f"sample {name}[{i}] overflows or underflows in {dtype}")
        arrays.append(jnp.asarray(array))
    return tuple(arrays)


def _scaled_update(value, coefficient, n, power):
    """Apply coefficient * n^(power/2) without rounding either factor out of range."""
    if not coefficient:
        return value * 0
    dtype = value.dtype
    limits = jnp.finfo(dtype)
    # A normal gradient and its normal update can differ by at most this exponent span.
    # Bound the integer power before allocating it, allowing the exact rate to cancel it.
    span = limits.maxexp - limits.minexp
    whole, half = divmod(power, 2)
    if n > 1 and (whole > span + coefficient.denominator.bit_length()
                  or whole + half < -span - coefficient.numerator.bit_length()):
        raise ValueError(f"cannot represent scaled update in {dtype}")
    ratio = coefficient * Fraction(n) ** whole
    shift = ratio.numerator.bit_length() - ratio.denominator.bit_length()
    # Round only the normalized significand. An odd power leaves one square root.
    normalized = float(ratio * Fraction(2) ** -shift)
    mantissa, exponent = math.frexp(normalized * (math.sqrt(n) if half else 1))
    exponent += shift
    if not -span <= exponent <= span:
        raise ValueError(f"cannot represent scaled update in {dtype}")
    # frexp gives a mantissa in [1/2, 1). Below the top exponent the factor stays finite even
    # after rounding to the dtype; at the top exponent a large mantissa rounds to infinity.
    if limits.minexp < exponent < limits.maxexp:
        return value * math.ldexp(mantissa, exponent)

    # Split only powers of two. Stop XLA folding them back into a lost scalar.
    product = value
    while not limits.minexp < exponent < limits.maxexp:
        part = max(limits.minexp, min(exponent // 2, limits.maxexp - 1))
        product = jax.lax.optimization_barrier(product * math.ldexp(1.0, part))
        exponent -= part
    product = product * math.ldexp(mantissa, exponent)

    def check(lost):
        """Reject an update that still overflows or disappears in storage precision."""
        if lost:
            raise ValueError(f"cannot represent scaled update in {dtype}")

    lost = jnp.any(~jnp.isfinite(product) | ((value != 0) & (product == 0)))
    if isinstance(lost, jax.core.Tracer):
        jax.debug.callback(check, lost)
    else:
        check(lost)
    return product


def train_step(apply, params, n, hyperparameters):
    """One explicit Runge-Kutta step on the declared sample. SGD is the one-stage method.

    Each stage evaluates the gradient on the same sample. The rate of a weight is
    the base rate times n**(rate_exponent/2).
    """
    h = hyperparameters
    method = h.optimizer
    if not method.a or len(method.a) != len(method.b):
        raise ValueError("Runge-Kutta needs at least one stage and one final weight per stage")
    for i, row in enumerate(method.a):
        if len(row) != i:
            raise ValueError(f"explicit Runge-Kutta row {i} must have {i} entries")
    x, y = sample_arrays(h)

    def field(p):
        grads = jax.grad(lambda p: jnp.sum((apply(p, x) - y) ** 2) / 2)(p)

        def scaled(path, g):
            """Scale the gradient in the coordinates of the stored matrix."""
            w = h.weights[weight_path(path)]
            return _scaled_update(g, -h.learning_rate, n, w.rate_exponent)
        return jax.tree_util.tree_map_with_path(scaled, grads)

    def advance(p, coefficients, stages):
        for c, k in zip(coefficients, stages):
            p = jax.tree_util.tree_map(lambda u, v: u + _scaled_update(v, c, n, 0), p, k)
        return p

    stages = []
    for row in method.a:
        stages.append(field(advance(params, row, stages)))
    return advance(params, method.b, stages)
