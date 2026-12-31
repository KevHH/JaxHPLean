"""What the user must declare: the hyperparameters that a JAX function does not show.

Exact numbers are integers, fractions or strings such as "1/10" or "0.1". Floats
are refused, because 0.1 the float is not one tenth and Lean reasons about the
exact number.
"""
from dataclasses import KW_ONLY, dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Mapping


def exact(value):
    if isinstance(value, bool) or not isinstance(value, (int, str, Fraction)):
        raise ValueError(f'{value!r} is not exact: write an integer, a Fraction or a string such as "0.1"')
    return Fraction(value)


@dataclass(frozen=True)
class Weight:
    """The rate exponent of one weight matrix, TWICE the power of the width n: the matrix
    trains at the rate learning_rate * n**(rate_exponent/2). Its initial standard deviation
    and the multiplier the code applies to it are read from the code, not declared.
    """
    _: KW_ONLY
    rate_exponent: int

    def __post_init__(self):
        if type(self.rate_exponent) is not int:
            raise ValueError("width exponents must be integers: twice the power of n")


@dataclass(frozen=True)
class RungeKutta:
    """An explicit Runge-Kutta method. Row i of `a` has i entries. Lean checks the shape."""
    a: tuple
    b: tuple

    def __post_init__(self):
        object.__setattr__(self, "a", tuple(tuple(map(exact, row)) for row in self.a))
        object.__setattr__(self, "b", tuple(map(exact, self.b)))


# Mirrors IR/RungeKuttaSyntax.lean. test_lean_side compares every entry with --conventions.
SGD = RungeKutta(((),), (1,))
HEUN = RungeKutta(((), (1,)), ("1/2", "1/2"))
RK4 = RungeKutta(((), ("1/2",), (0, "1/2"), (0, 0, 1)), ("1/6", "1/3", "1/3", "1/6"))


@dataclass(frozen=True)
class Hyperparameters:
    """The declaration that goes with a network: what its JAX function does not show.

    `weights` maps the path of each matrix in the parameters, such as "hidden" or
    "layers/0", to its rate exponent. `learning_rate` is the base rate, fixed as the
    width grows. Every step is taken on the one sample (`input`, `target`) with
    the loss sum((prediction - target)**2) / 2.
    """
    weights: Mapping[str, Weight]
    learning_rate: Fraction
    input: tuple
    target: tuple
    optimizer: RungeKutta

    def __post_init__(self):
        object.__setattr__(self, "weights", MappingProxyType(dict(self.weights)))
        object.__setattr__(self, "learning_rate", exact(self.learning_rate))
        object.__setattr__(self, "input", tuple(map(exact, self.input)))
        object.__setattr__(self, "target", tuple(map(exact, self.target)))
