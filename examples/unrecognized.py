"""The network of maximal_update.py with one learning rate for both weights: no recipe.

Run from the project root:
PYTHONPATH=JaxHPLean/Jax/python .venv-scaling/bin/python examples/unrecognized.py"""
from scaling_frontend import SGD, Hyperparameters, Weight, adapt, certify
from scaling_frontend.certify import summary

from maximal_update import family

# The muP initialization with one learning rate for both weights.
declaration = Hyperparameters(
    {"hidden": Weight(rate_exponent=0), "readout": Weight(rate_exponent=0)},
    "1/10", input=["9/10"], target=["7/10"], optimizer=SGD)

if __name__ == "__main__":
    print(summary(certify(adapt(family, declaration))))
