#!/usr/bin/env python3
"""Check the actual executable sources with bundled Lean; never invokes Lake.

Every module that `scaling-check` and `scaling-certify` are built from is compiled here with
only Lean's own library on the path, so an import of mathlib or LeanArchitect fails."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

from audit import ALLOWED_AXIOMS, CERTIFIER, PROTOCOL, audit_axioms, import_closure, source
from audit import record_dir  # noqa: E402
from verify import ROOT, check_report

CORE_AUDITS = ["JaxHPLean.check_iff", "JaxHPLean.CoreTests.unknown_rejected"]
MAIN = "JaxHPLean.Checker.Main"


def main():
    toolchain = (ROOT / "lean-toolchain").read_text().strip()
    target = ROOT / ".build" / "core"
    env = dict(os.environ, LEAN_PATH=str(target))

    def lean(*args):
        result = subprocess.run(["lean", "+" + toolchain, *args], cwd=ROOT,
                                env=env, text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        return result.stdout

    version = lean("--version").strip()
    modules = import_closure(ROOT, MAIN, CERTIFIER)
    for module in modules:
        if module == MAIN:
            continue  # compiled and run below
        olean = (target / source(module)).with_suffix(".olean")
        olean.parent.mkdir(parents=True, exist_ok=True)
        print(lean("-o", str(olean), source(module)), end="")
    audit = lean("JaxHPLeanTest/Core.lean")
    audit_axioms(audit, CORE_AUDITS)
    print(audit, end="")
    first, second = lean("--run", source(MAIN)), lean("--run", source(MAIN))
    count = check_report(first, second)
    paths = [source(m) for m in modules] + [
             "JaxHPLeanTest/Core.lean", "scripts/verify_core.py",
             "scripts/verify.py", "scripts/audit.py", "lean-toolchain",
             str(PROTOCOL)]
    result = {
        "toolchain": version, "allowed_axioms": ALLOWED_AXIOMS, "compiled_modules": modules,
        "core_tests": "passed", "axiom_audit": audit.strip(), "fixture_count": count,
        "json_byte_stable": True, "report_sha256": hashlib.sha256(first.encode()).hexdigest(),
        "source_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths},
        "scope": "Executable core only; mathematical probability and semantic soundness are not verified by this check."
    }
    (record_dir(ROOT) / "core-verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS: bundled-Lean core, {len(modules)} modules without mathlib, "
          f"{len(CORE_AUDITS)} axiom audits, "
          f"{count} fixtures, byte-stable JSON")


if __name__ == "__main__":
    main()
