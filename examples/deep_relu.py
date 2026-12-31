"""Three layers under muP, stored as a list of kernels in (input, output) order.

Run from the project root:
PYTHONPATH=JaxHPLean/Jax/python .venv-scaling/bin/python examples/deep_relu.py"""
import jax
import jax.numpy as jnp

from scaling_frontend import SGD, Hyperparameters, Weight, adapt, certify
from scaling_frontend.certify import summary


def family(n):
    """Three layers as a list of kernels in (input, output) order."""
    sizes, scales = (3, n, n, 2), (1, 1 / jnp.sqrt(n), 1 / n)

    def init(key):
        keys = jax.random.split(key, 3)
        return [s * jax.random.normal(k, (i, o))
                for k, s, i, o in zip(keys, scales, sizes, sizes[1:])]

    def apply(params, x):
        *hidden, last = params
        for w in hidden:
            x = jnp.maximum(x @ w, 0)
        return x @ last

    return init, apply


declaration = Hyperparameters(
    {"0": Weight(rate_exponent=2), "1": Weight(rate_exponent=0),
     "2": Weight(rate_exponent=-2)},
    "1/10", input=["1", "-1/2", "0"], target=["1", "0"], optimizer=SGD)

if __name__ == "__main__":
    print(summary(certify(adapt(family, declaration))))
