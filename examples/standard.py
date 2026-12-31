"""The standard parametrization under SGD: the forward pass of maximal_update.py, readout at 1/√n.

Run from the project root:
PYTHONPATH=JaxHPLean/Jax/python .venv-scaling/bin/python examples/standard.py"""
import jax
import jax.numpy as jnp

from scaling_frontend import SGD, Hyperparameters, Weight, adapt, certify
from scaling_frontend.certify import summary

from maximal_update import family as maximal_update


def family(n):
    def init(key):
        a, b = jax.random.split(key)
        return {"hidden": jax.random.normal(a, (n, 1)),
                "readout": jax.random.normal(b, (1, n)) / jnp.sqrt(n)}

    return init, maximal_update(n)[1]


declaration = Hyperparameters(
    {"hidden": Weight(rate_exponent=0), "readout": Weight(rate_exponent=0)},
    "1/10", input=["9/10"], target=["7/10"], optimizer=SGD)

if __name__ == "__main__":
    print(summary(certify(adapt(family, declaration))))
