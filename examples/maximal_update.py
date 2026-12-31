"""muP under SGD: one hidden identity layer, the readout starting at scale 1/n.

Run from the project root:
PYTHONPATH=JaxHPLean/Jax/python .venv-scaling/bin/python examples/maximal_update.py"""
import jax

from scaling_frontend import SGD, Hyperparameters, Weight, adapt, certify
from scaling_frontend.certify import summary


def family(n):
    """One hidden identity layer. The readout starts at scale 1/n."""
    def init(key):
        a, b = jax.random.split(key)
        return {"hidden": jax.random.normal(a, (n, 1)), "readout": jax.random.normal(b, (1, n)) / n}

    def apply(params, x):
        return params["readout"] @ (params["hidden"] @ x)

    return init, apply


declaration = Hyperparameters(
    {"hidden": Weight(rate_exponent=2), "readout": Weight(rate_exponent=-2)},
    "1/10", input=["9/10"], target=["7/10"], optimizer=SGD)

if __name__ == "__main__":
    print(summary(certify(adapt(family, declaration))))
