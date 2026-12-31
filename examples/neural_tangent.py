"""The neural tangent parametrization under SGD: weights at scale one, the code divides by √n.

Run from the project root:
PYTHONPATH=JaxHPLean/Jax/python .venv-scaling/bin/python examples/neural_tangent.py"""
import jax
import jax.numpy as jnp

from scaling_frontend import SGD, Hyperparameters, Weight, adapt, certify
from scaling_frontend.certify import summary


def family(n):
    """All weights start at scale one. The code divides by the root of the width."""
    def init(key):
        a, b = jax.random.split(key)
        return {"hidden": jax.random.normal(a, (n, 1)), "readout": jax.random.normal(b, (1, n))}

    def apply(params, x):
        h = params["hidden"] @ x
        return params["readout"] @ h / jnp.sqrt(h.shape[0])

    return init, apply


declaration = Hyperparameters(
    {"hidden": Weight(rate_exponent=0), "readout": Weight(rate_exponent=0)},
    "1/10", input=["9/10"], target=["7/10"], optimizer=SGD)

if __name__ == "__main__":
    print(summary(certify(adapt(family, declaration))))
