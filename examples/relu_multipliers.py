"""The network of relu.py with the input factor in the code.

Run from the project root:
PYTHONPATH=JaxHPLean/Jax/python .venv-scaling/bin/python examples/relu_multipliers.py"""
import jax
import jax.numpy as jnp

from scaling_frontend import SGD, Hyperparameters, Weight, adapt, certify
from scaling_frontend.certify import summary


def family(n):
    """`relu` with the input factor in the code, as in `maximal_update_multipliers`."""
    def init(key):
        a, b = jax.random.split(key)
        return {"hidden": jax.random.normal(a, (n, 1)) / jnp.sqrt(n),
                "readout": jax.random.normal(b, (1, n)) / n}

    def apply(params, x):
        return params["readout"] @ jax.nn.relu(jnp.sqrt(n) * (params["hidden"] @ x))

    return init, apply


declaration = Hyperparameters(
    {"hidden": Weight(rate_exponent=0), "readout": Weight(rate_exponent=-2)},
    "1/10", input=[1], target=["7/10"], optimizer=SGD)

if __name__ == "__main__":
    print(summary(certify(adapt(family, declaration))))
