/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Desiderata

/-! A certificate imports the desiderata. For bounded steps and a negative cross exponent
(`Jax.factorSpec`), it evaluates the stability polynomial over the rationals and casts it to
the reals with `FC.residualFactor_cast`. The zero sample takes priority and uses factor 0.
A one-step fit proof also uses 0, so stability can use a different factor from the polynomial
in `Desiderata.Dense.bounded_residual_factor`. See README.md and scripts/verify_fc.py. -/
