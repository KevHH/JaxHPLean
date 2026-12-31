"""The network of deep_relu.py with the width factors in the code.

Run from the project root:
PYTHONPATH=JaxHPLean/Jax/python .venv-scaling/bin/python examples/deep_relu_multipliers.py"""
import jax
import jax.numpy as jnp

from scaling_frontend import SGD, Hyperparameters, Weight, adapt, certify
from scaling_frontend.certify import summary


def family(n):
    """`deep_relu` with the factors in the code, as above."""
    def init(key):
        keys = jax.random.split(key, 3)
        return [jax.random.normal(k, (i, o)) / jnp.sqrt(n)
                for k, i, o in zip(keys, (3, n, n), (n, n, 2))]

    def apply(params, x):
        first, second, last = params
        h = jax.nn.relu(jnp.sqrt(n) * (x @ first))
        return 1 / jnp.sqrt(n) * (jax.nn.relu(h @ second) @ last)

    return init, apply


declaration = Hyperparameters(
    {"0": Weight(rate_exponent=0),
     "1": Weight(rate_exponent=0),
     "2": Weight(rate_exponent=0)},
    "1/10", input=["1", "-1/2", "0"], target=["1", "0"], optimizer=SGD)

if __name__ == "__main__":
    print(summary(certify(adapt(family, declaration))))
