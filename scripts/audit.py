"""Library and certificate axiom audits."""
import re
import sys
from pathlib import Path

# The protocol has no JAX dependency. Bundled-Lean verification runs on system Python.
PROTOCOL = Path("JaxHPLean/Jax/python/scaling_frontend/protocol.py")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / PROTOCOL.parent))
from protocol import ALLOWED_AXIOMS, parse_json

CERTIFIER = "JaxHPLean.Jax.Certify"


def library_audit(run, library):
    """Run the private import audit and return its count and actual sorryAx dependencies."""
    out = run("env", f"AUDIT_CONJECTURES={int(library == 'Conjectures')}",
              "lake", "env", "lean", "Audit/Axioms.lean")
    found = re.search(r"^audit passed: (.+)$", out, re.M)
    report = parse_json(found.group(1)) if found else {}
    if report.get("library") != library:
        raise RuntimeError(f"Axiom audit of {library} did not pass\n{out}")
    return report


def source(module):
    """The project source file for a Lean module."""
    return module.replace(".", "/") + ".lean"


def import_closure(root, *modules):
    """Project modules in dependency order, including each required root."""
    ordered = []
    seen = set()

    def visit(module):
        """Follow local imports, including public and meta imports."""
        if module in seen:
            return
        seen.add(module)
        text = (root / source(module)).read_text()
        imports = r"^[ \t]*(?:(?:public|meta|private) +)*import +(JaxHPLean(?:\.\w+)*)\b"
        for dependency in re.findall(imports, text, re.M):
            visit(dependency)
        ordered.append(module)

    for module in modules:
        visit(module)
    return ordered


def audit_declarations(report, inventory):
    """Check names and axioms, plus proved references, theorem kinds and polarity.

    Replay recognizes a constraint across its proposition variants. The certifier binds
    each full proposition to the manifest before writing the certificate.
    """
    declared = report["declarations"]
    expected = {"Generated." + d["name"]: set(d["axioms"]) for d in declared}
    if (len(expected) != len(declared)
            or sorted(row["name"] for row in inventory) != sorted(expected)):
        raise RuntimeError("Certificate declarations differ from the report")

    proved = {}
    for v in report["verdicts"]:
        theorem = v["theorem"]
        if v["status"] == "proved":
            claim = f"{v['constraint']}_{v['verdict']}"
            if (v["verdict"] not in ("holds", "fails") or theorem != claim
                    or "Generated." + claim not in expected or claim in proved):
                raise RuntimeError(f"Wrong theorem reference for {claim}")
            proved[claim] = v
        elif theorem is not None:
            raise RuntimeError(f"Unexpected theorem for {v['constraint']}")

    for row in inventory:
        name = row["name"].removeprefix("Generated.")
        if name in proved and proved[name].get("kind") != row["kind"]:
            raise RuntimeError(f"Reported declaration kind differs for {name}")
        if ((name in proved and row["kind"] != "theorem")
                or row["claim"] != (name if name in proved else None)):
            raise RuntimeError(f"Wrong declaration kind or proposition for {name}")
        if set(row["axioms"]) != expected[row["name"]]:
            raise RuntimeError(f"Elaborated dependencies differ for {name}")
    return expected


def audit_axioms(output, expected):
    """Require one axiom print per expected declaration and check every dependency."""
    pattern = (r"^'([^']+)' (?:depends on axioms:\s*\[([^\]]*)\]"
               r"|does not depend on any axioms)")
    results = re.findall(pattern, output, re.M)
    if not expected or sorted(name for name, _ in results) != sorted(set(expected)):
        raise RuntimeError(f"Expected axiom prints for {expected}, got\n{output}")
    actual = {}
    for name, group in results:
        deps = {item.strip() for item in group.split(",") if item.strip()}
        if extra := deps.difference(ALLOWED_AXIOMS):
            raise RuntimeError(f"Unapproved axioms of {name}: {extra}")
        actual[name] = deps
    if "sorry" in output:
        raise RuntimeError(output)
    return actual


def record_dir(root):
    """The folder of the records that the replay scripts write: .build/records/, not tracked."""
    path = root / ".build" / "records"
    path.mkdir(parents=True, exist_ok=True)
    return path
