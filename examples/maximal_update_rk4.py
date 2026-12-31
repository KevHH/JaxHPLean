"""The network of maximal_update.py, with the same declaration, under RK4.

Run from the project root:
PYTHONPATH=JaxHPLean/Jax/python .venv-scaling/bin/python examples/maximal_update_rk4.py"""
from scaling_frontend import RK4, Hyperparameters, Weight, adapt, certify
from scaling_frontend.certify import summary

from maximal_update import family

declaration = Hyperparameters(
    {"hidden": Weight(rate_exponent=2), "readout": Weight(rate_exponent=-2)},
    "1/10", input=["9/10"], target=["7/10"], optimizer=RK4)

if __name__ == "__main__":
    print(summary(certify(adapt(family, declaration))))
