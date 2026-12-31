"""muP with one learning rate for both weights and the width factors in the code, under Heun.

Run from the project root:
PYTHONPATH=JaxHPLean/Jax/python .venv-scaling/bin/python examples/maximal_update_multipliers.py"""
import jax
import jax.numpy as jnp

from scaling_frontend import HEUN, Hyperparameters, Weight, adapt, certify
from scaling_frontend.certify import summary


def family(n):
    """The same network with one learning rate for both weights. The factors sit in the
    code, as in Table 1 of arXiv:2011.14522."""
    def init(key):
        a, b = jax.random.split(key)
        return {"hidden": jax.random.normal(a, (n, 1)) / jnp.sqrt(n),
                "readout": jax.random.normal(b, (1, n)) / jnp.sqrt(n)}

    def apply(params, x):
        return params["readout"] @ (jnp.sqrt(n) * (params["hidden"] @ x)) / jnp.sqrt(n)

    return init, apply


declaration = Hyperparameters(
    {"hidden": Weight(rate_exponent=0),
     "readout": Weight(rate_exponent=0)},
    "1/10", input=["9/10"], target=["7/10"], optimizer=HEUN)

if __name__ == "__main__":
    print(summary(certify(adapt(family, declaration))))
