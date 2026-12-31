"""The example networks of examples/, for the tests and scripts/verify_fc.py.

`EXAMPLES` maps each name in `NAMES`, in order, to `(family, declaration)` of
examples/<name>.py. The generated files of an example are manifests/<name>.json,
reports/<name>.json and certificates/<name>.lean in examples/. Importing this module
fails if a network in examples/ is not listed, or a listed name has no file.
"""
import importlib
import sys
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[4] / "examples"
MANIFESTS, REPORTS, CERTIFICATES = (FOLDER / s for s in ("manifests", "reports", "certificates"))
NAMES = ("maximal_update", "maximal_update_rk4", "maximal_update_multipliers", "standard",
         "neural_tangent", "neural_tangent_heun", "neural_tangent_rk4", "relu", "relu_multipliers",
         "deep_relu", "deep_relu_multipliers", "slow_input", "unrecognized")

files = {p.stem for p in FOLDER.glob("*.py")}
if files != set(NAMES):
    raise RuntimeError(f"examples/ and NAMES differ: unlisted {sorted(files - set(NAMES))}, "
                       f"without a file {sorted(set(NAMES) - files)}")
# As `python examples/<name>.py` does, so that a variant can import its sibling's family.
sys.path.insert(0, str(FOLDER))
EXAMPLES = {name: (module.family, module.declaration)
            for name, module in zip(NAMES, map(importlib.import_module, NAMES))}
