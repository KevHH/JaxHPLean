"""The network of maximal_update.py with its input weights trained at rate one: no recipe.

Run from the project root:
PYTHONPATH=JaxHPLean/Jax/python .venv-scaling/bin/python examples/slow_input.py"""
from scaling_frontend import SGD, Hyperparameters, Weight, adapt, certify
from scaling_frontend.certify import summary

from maximal_update import family

# The muP output layer with the input weights trained at rate one: no recipe, but no step
# coefficient grows with the width, and the features freeze.
declaration = Hyperparameters(
    {"hidden": Weight(rate_exponent=0), "readout": Weight(rate_exponent=-2)},
    "1/10", input=["9/10"], target=["7/10"], optimizer=SGD)

if __name__ == "__main__":
    print(summary(certify(adapt(family, declaration))))
