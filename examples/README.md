# Examples

These 13 networks show the styles of JAX code that the reader accepts, and the verdicts that each network gets.

```
examples/
  README.md                  this file
  <name>.py                  a network in JAX and its declaration, as a user writes them
  manifests/<name>.json      what adapt writes: the IR that Lean reads
  reports/<name>.json        what scaling-certify reports
  certificates/<name>.lean   the certificate Lean checked, replayable with lake env lean
```

`scripts/verify_fc.py` regenerates the files in `.build/fc` and compares the regenerated files with the files in the three subfolders. With `--update`, the script rewrites the files in the three subfolders.

Run an example from the project root, after `lake build JaxHPLean scaling-certify`: `PYTHONPATH=JaxHPLean/Jax/python .venv-scaling/bin/python examples/maximal_update.py`.

| Example | What it shows | Proved, diagnostic, unknown |
| --- | --- | --- |
| [`maximal_update`](maximal_update.py) | muP under SGD, with the readout starting at scale 1/n | 8, 0, 0 |
| [`maximal_update_rk4`](maximal_update_rk4.py) | the same muP network under RK4 | 8, 0, 0 |
| [`maximal_update_multipliers`](maximal_update_multipliers.py) | muP under Heun, with the factors in the code and one learning rate for both weights | 8, 0, 0 |
| [`standard`](standard.py) | the standard parametrization under SGD | 5, 0, 3 |
| [`neural_tangent`](neural_tangent.py) | under SGD, all weights start at scale one and the code divides by √n | 8, 0, 0 |
| [`neural_tangent_heun`](neural_tangent_heun.py) | at rate 7/5, 2ηx² lies outside the stable range of Heun | 8, 0, 0 |
| [`neural_tangent_rk4`](neural_tangent_rk4.py) | at rate 7/5, 2ηx² lies inside the stable range of RK4 | 8, 0, 0 |
| [`relu`](relu.py) | one hidden ReLU layer under muP, with training input 1 | 5, 2, 1 |
| [`relu_multipliers`](relu_multipliers.py) | `relu` with the input factor in the code | 5, 2, 1 |
| [`deep_relu`](deep_relu.py) | three layers, as a list of kernels in (input, output) order | 4, 3, 1 |
| [`deep_relu_multipliers`](deep_relu_multipliers.py) | `deep_relu` with the factors in the code | 4, 3, 1 |
| [`slow_input`](slow_input.py) | the muP readout, with the input weights trained at rate one. The network follows no recipe, but its steps stay bounded and its features are frozen. | 8, 0, 0 |
| [`unrecognized`](unrecognized.py) | the muP initialization with one learning rate for both weights | 4, 1, 3 |

In all, the examples get 104 verdicts, of which 83 are proved, 11 are diagnostic and 10 are unknown.
