"""The network of neural_tangent.py under Heun at rate 7/5, outside Heun's stable range.

Run from the project root:
PYTHONPATH=JaxHPLean/Jax/python .venv-scaling/bin/python examples/neural_tangent_heun.py"""
from scaling_frontend import HEUN, Hyperparameters, Weight, adapt, certify
from scaling_frontend.certify import summary

from neural_tangent import family

# For both methods 2ηx² = 2 · (7/5) · (9/10)² lies outside heun_range and inside rk4_range.
declaration = Hyperparameters(
    {"hidden": Weight(rate_exponent=0), "readout": Weight(rate_exponent=0)},
    "7/5", input=["9/10"], target=["7/10"], optimizer=HEUN)

if __name__ == "__main__":
    print(summary(certify(adapt(family, declaration))))
