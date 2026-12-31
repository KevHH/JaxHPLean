"""One hidden ReLU layer with the muP initialization of maximal_update.py, training input 1.

Run from the project root:
PYTHONPATH=JaxHPLean/Jax/python .venv-scaling/bin/python examples/relu.py"""
import jax

from scaling_frontend import SGD, Hyperparameters, Weight, adapt, certify
from scaling_frontend.certify import summary

from maximal_update import family as maximal_update


def family(n):
    def apply(params, x):
        return params["readout"] @ jax.nn.relu(params["hidden"] @ x)

    return maximal_update(n)[0], apply


declaration = Hyperparameters(
    {"hidden": Weight(rate_exponent=2), "readout": Weight(rate_exponent=-2)},
    "1/10", input=[1], target=["7/10"], optimizer=SGD)

if __name__ == "__main__":
    print(summary(certify(adapt(family, declaration))))
