#!/usr/bin/env python3
"""Rebuild the library, audit axioms, and check the executable report.

    python3 scripts/verify.py        core, Conjectures, tests, executable

Lake uses the project manifest and may fetch missing dependencies. Use
verify_core.py for the bundled-Lean check that never invokes Lake.
"""
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

if not __debug__:
    raise SystemExit("Verification requires Python assertions. Run python3 without -O.")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audit import ALLOWED_AXIOMS, PROTOCOL, library_audit, parse_json  # noqa: E402
from audit import record_dir  # noqa: E402

# Coverage only. The rule and its parameters determine every expected result.
FIXTURES = {"orthogonal", "aligned", "reflection", "collapse", "opaque",
            "invalid-budget", "invalid-variance"}


def lean_files(folder):
    """Library sources. The generated example certificates are in examples/, outside it."""
    return sorted((ROOT / folder).rglob("*.lean"))


def run(*args):
    result = subprocess.run(args, cwd=ROOT, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{' '.join(args)} failed:\n{result.stdout}{result.stderr}")
    return result.stdout


def scan(paths):
    """Lexical guard. The kernel-level check is the axiom audit below."""
    for path in paths:
        code = re.sub(r"/-.*?-/|--[^\n]*", "", path.read_text(), flags=re.S)
        constructs = re.findall(r"\b(sorry|admit|axiom|native_decide)\b", code)
        if constructs:
            raise AssertionError(f"Unapproved proof construct in {path.relative_to(ROOT)}")


def audit(test_file, library):
    """Replay the worked examples and audit all declarations, including private ones."""
    run("lake", "env", "lean", test_file)
    return library_audit(run, library)


def check_node(node):
    """Expand the local mean square bound and verify its side conditions and obligations."""
    rule, a = node["rule"], Fraction(node["scale"])
    params = {k: Fraction(v) for k, v in node["parameters"].items()}
    required = {"mean square(h) is integrable", "mean square(b) is integrable",
                "pairing(h,b) is integrable"}
    if rule in ("orthogonal_second_moment", "alignment_and_second_moment"):
        v = params["variance"]
        valid = v >= 0
        bound = 1 + a ** 2 * v
        required.add(f"E[mean square(b)] ≤ ({v}) * E[mean square(h)]")
        if rule == "orthogonal_second_moment":
            assert set(params) == {"variance"}, node
            required.add("E[pairing(h,b)] = 0")
        else:
            assert set(params) == {"variance", "alignment"}, node
            d = params["alignment"]
            valid = valid and a >= 0
            bound += 2 * a * d
            required.add(f"E[pairing(h,b)] ≤ ({d}) * E[mean square(h)]")
    elif rule == "exact_pairing_budget":
        assert set(params) == {"budget"}, node
        budget = params["budget"]
        valid, bound = True, 1 + budget
        required.add(f"2 * ({a}) * E[pairing(h,b)] + ({a})^2 * E[mean square(b)] "
                     f"≤ ({budget}) * E[mean square(h)]")
    else:
        assert rule == "unknown" and not params, node
        required.add("No moment bound supplied")
        valid, bound = False, None
    assert sorted(required) == sorted(node["obligations"]), node
    if valid and bound >= 0:
        assert node["status"] == "conditional" and Fraction(node["local_factor"]) == bound, node
        return bound
    assert node["status"] == ("unknown" if rule == "unknown" else "invalid_contract"), node
    assert node["local_factor"] is None, node
    return None


def check_report(first, second):
    """Check fixture coverage separately from the product of the valid node bounds."""
    assert first == second, "JSON generation was not byte-stable"
    fixtures = parse_json(first)["fixtures"]
    assert sorted(f["fixture"] for f in fixtures) == sorted(FIXTURES)
    for fixture in fixtures:
        assert fixture["terminal_obligation"] == "The final stream mean square is integrable", fixture
        product = Fraction(1)
        status = "conditional"
        for node in fixture["nodes"]:
            bound = check_node(node)
            if bound is not None:
                product *= bound
            elif node["rule"] != "unknown":
                status = "invalid_contract"
            elif status == "conditional":
                status = "unknown"
        accepted = status == "conditional"
        assert fixture["accepted"] is accepted and fixture["status"] == status, fixture
        if accepted:
            assert Fraction(fixture["factor"]) == product, fixture
        else:
            assert fixture["factor"] is None, fixture
    return len(fixtures)


def main():
    sources = [ROOT / name for name in ("JaxHPLean.lean", "JaxHPLeanTest/Library.lean",
                                        "JaxHPLeanTest/Core.lean")]
    sources += lean_files("JaxHPLean")
    scan(sources)

    manifest = parse_json((ROOT / "lake-manifest.json").read_text())
    pinned = next(p for p in manifest["packages"] if p["name"] == "mathlib")["rev"]
    installed = run("git", "-C", ".lake/packages/mathlib", "rev-parse", "HEAD").strip()
    assert installed == pinned, (installed, pinned)

    run("lake", "build")
    core = audit("JaxHPLeanTest/Library.lean", "JaxHPLean")
    run("lake", "build", "Conjectures")
    sources.append(ROOT / "Conjectures.lean")
    conjectures = library_audit(run, "Conjectures")
    audited = {"JaxHPLean": core["count"], "Conjectures": conjectures["count"]}
    fixtures = check_report(run("lake", "exe", "scaling-check"), run("lake", "exe", "scaling-check"))

    lines = lambda folder: sum(len(p.read_text().splitlines()) for p in lean_files(folder))
    record = {
        "as_of": datetime.now(timezone.utc).date().isoformat(),
        "toolchain": run("lake", "env", "lean", "--version").strip(),
        "mathlib_commit": installed,
        "allowed_axioms": ALLOWED_AXIOMS,
        "declarations_audited": audited,
        "conjectures": conjectures["conjectures"],
        "dependents": conjectures["dependents"],
        "core_modules": len(lean_files("JaxHPLean")),
        "core_lines": lines("JaxHPLean"),
        "fixture_count": fixtures,
        "json_byte_stable": True,
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sources + [ROOT / "lean-toolchain", ROOT / "lakefile.toml",
                                              ROOT / "lake-manifest.json",
                                              ROOT / "scripts/verify.py",
                                              ROOT / "scripts/audit.py",
                                              ROOT / "Audit/Axioms.lean",
                                              ROOT / PROTOCOL]},
    }
    (record_dir(ROOT) / "verification.json").write_text(json.dumps(record, indent=2) + "\n")
    total = sum(audited.values())
    print(f"PASS: build, {total} declarations audited for axioms "
          f"({', '.join(audited)}), {fixtures} fixtures, byte-stable JSON")


if __name__ == "__main__":
    main()
