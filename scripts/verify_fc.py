#!/usr/bin/env python3
"""Replay the JAX workflow using .venv-scaling/bin/python.

Python reads each example network from its symbolic JAX trace, attaches its
declaration and writes a JSON manifest. Lean (`scaling-certify`) reads the
manifest, proves the certificate and writes the report. This script does that for
every example, replays the certificates standalone, runs the Python tests and the
negative controls, and records the evidence.

    verify_fc.py            compare with the checked-in manifests, reports and certificates
                            in examples/manifests, examples/reports and examples/certificates
    verify_fc.py --update   rewrite them, for review with git diff
"""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from datetime import datetime, timezone
from fractions import Fraction

ROOT = Path(__file__).resolve().parents[1]
JAX = ROOT / "JaxHPLean" / "Jax"
sys.path[:0] = [str(JAX / "python"), str(JAX / "python" / "tests"), str(ROOT / "scripts")]
os.environ["PYTHONPATH"] = str(JAX / "python")  # for the unit tests, which run in a child process

import jax
import jaxlib
from audit import (ALLOWED_AXIOMS, CERTIFIER, audit_axioms, audit_declarations, import_closure,
                   library_audit, parse_json, source)
from audit import record_dir  # noqa: E402
from scaling_frontend import adapt
from scaling_frontend.protocol import reported_factor
from scaling_frontend.certify import certify_file, run_certifier, summary
from shipped_examples import CERTIFICATES, EXAMPLES, FOLDER, MANIFESTS, REPORTS

TRAINING = ("explosion", "feature_learning", "residual_factor", "step_size_stability")
INVENTORY = ROOT / "Audit/CertificateInventory.lean"


def run(*args, succeeds=True):
    p = subprocess.run(args, cwd=ROOT, text=True, capture_output=True)
    if (p.returncode == 0) != succeeds:
        raise RuntimeError(f"Unexpected exit status {p.returncode}: {args}\n{p.stdout}\n{p.stderr}")
    return p.stdout + p.stderr


def audit_certificate(report, path, output):
    """Check theorem existence, kind, polarity, references and axioms on replay.

    The certifier checks each full proposition against the manifest before emission.
    """
    inventory = parse_json(run("lake", "env", "lean", "--run", str(INVENTORY), str(path)))
    expected = audit_declarations(report, inventory)
    if audit_axioms(output, expected) != expected:
        raise RuntimeError("Standalone dependencies differ from the report")


def controls(reports):
    """Choose proved claims by their hypotheses and mutate one literal or polarity."""
    def proved(constraint, polarity):
        """Yield reports that actually prove this side of the constraint."""
        for name, report in reports.items():
            for v in report["verdicts"]:
                if (v["constraint"], v["status"], v["verdict"]) == (constraint, "proved", polarity):
                    yield name, v, report["manifest"]

    name, recipe, _ = next(proved("standard", "holds"))
    proof = recipe["theorem"]
    cases = [(name, proof, "= true", "= false", proof,
              r"Tactic `decide` proved that the proposition\s+matchesRecipe .* = false\s+is false")]

    factors = {name: reported_factor(v) for name, v, _ in proved("residual_factor", "holds")}
    name, stability, _ = next(case for case in proved("step_size_stability", "fails")
                              if case[0] in factors)
    proof = stability["theorem"]
    cases.append((name, proof, "¬ Dense.StepSizeStable", "Dense.StepSizeStable", proof,
                  r"Tactic `rewrite` failed: .*¬.*in the target expression"
                  r"\s+\|↑residualFactor\| < 1"))
    for constraint, predicate in (("explosion", "Dense.Explodes"),
                                  ("residual_factor", "Dense.ResidualFactor")):
        name, verdict, _ = next(proved(constraint, "fails"))
        proof = verdict["theorem"]
        term = re.escape(predicate)
        cases.append((name, proof, "¬ " + predicate, predicate, proof,
                      rf"(?:Application type|Type) mismatch.*has type.*¬{term} .*"
                      rf"but is expected to have type[^¬]*{term} "))

    # Negating a nonzero factor breaks the rational equality without changing stability.
    name, factor = max(((name, q) for name, q in factors.items() if q),
                       key=lambda pair: pair[1].denominator)
    cases.append((name, "residualFactor", f":= {factor}\n", f":= {-factor}\n",
                  "residualFactor_checked",
                  r"Tactic `decide` (?:failed to reduce|proved that the proposition).*"
                  r"method\.stabilityRat .* =\s+residualFactor"))

    for name, feature, manifest in proved("feature_learning", "holds"):
        if not any(layer["activation"] == "relu" for layer in manifest["layers"]):
            continue
        tableau = manifest["optimizer"]
        weights = list(map(Fraction, tableau["b"]))
        live = [i for i, b in enumerate(weights) if b]
        # Euler after pruning has one nonzero final weight and that row uses no earlier slope.
        if len(live) == 1:
            stage, = live
            if weights[stage] == 1 and not any(map(Fraction, tableau["a"][stage])):
                break
    else:
        raise RuntimeError("Need a proved ReLU movement claim with a tableau reducing to Euler")
    proof = feature["theorem"]
    x, = map(Fraction, manifest["repeated_sample"]["input"])
    # The proof rewrites the sample to (1, target) by Rat.cast_one, which needs input 1.
    cases.append((name, "input", f":= {x}\n", f":= {x + 1}\n", proof,
                  rf"Application type mismatch: The argument\s+Rat\.cast_one\s+has type"
                  rf"\s+↑1 = 1\s+but is expected to have type\s+↑input = {x}\s"))
    old = ", [" + ", ".join(map(str, weights)) + "]⟩"
    weights[stage] += 1
    new = ", [" + ", ".join(map(str, weights)) + "]⟩"
    cases.append((name, "method", old, new, proof,
                  r"Tactic `decide` proved that the proposition\s+method\.reduce = euler"
                  r"\s+is false"))
    return cases


def offset(text, line, column):
    """The text offset of a Lean position: lines from 1, columns in codepoints from 0."""
    starts = [0] + [i + 1 for i, c in enumerate(text) if c == "\n"]
    return starts[line - 1] + column


def declaration_ranges(path):
    """Lean's source range of each declaration of a certificate that compiles, as offsets."""
    text = path.read_text()
    rows = parse_json(run("lake", "env", "lean", "--run", str(INVENTORY), str(path)))
    return {row["name"].removeprefix("Generated."):
            (offset(text, *row["range"][:2]), offset(text, *row["range"][2:]))
            for row in rows if row["range"]}


def tamper(text, ranges, name, old, new, proof):
    """Replace `old` once in declaration `name`, through the end of its last line. Return the
    changed text and the range of `proof` in it."""
    start, end = ranges[name]
    stop = text.find("\n", end) + 1 or len(text)
    block = text[start:stop]
    if block.count(old) != 1 or old == new:
        raise RuntimeError(f"Expected one change to {name}: {old!r}")
    at = start + block.index(old)
    first, last = ranges[proof]
    if at >= last:
        raise RuntimeError(f"The change to {name} follows {proof}")
    shift = len(new) - len(old)
    return text[:at] + new + text[at + len(old):], (first + shift * (at < first), last + shift)


def check_rejection(path, changed, span, proof, diagnostic):
    """Replay the changed certificate up to the end of the intended proof, so no later
    declaration can fail in its place. Every error must lie in that proof's range, which Lean
    gave for the unchanged certificate, and explain the failed step."""
    first, last = span
    path.write_text(changed[:last])
    try:
        output = run("lake", "env", "lean", "--json", str(path), succeeds=False)
    except RuntimeError as exc:
        raise RuntimeError(f"Expected rejection in {proof}, but Lean accepted it") from exc
    messages = map(parse_json, output.splitlines())
    errors = [m for m in messages if m["severity"] == "error"]
    if not errors or any(Path(m["fileName"]).resolve() != path.resolve()
                         or not first <= offset(changed, **m["pos"]) <= last
                         or not re.match(diagnostic, m["data"], re.S) for m in errors):
        raise RuntimeError(f"Expected rejection in {proof} matching {diagnostic}\n{output}")


def check_controls(folder, reports):
    """Replay an unchanged certificate, then require rejection at each affected proof."""
    path = folder / "control.lean"
    cases = controls(reports)
    positive = cases[0][0]
    path.write_bytes((folder / f"{positive}.lean").read_bytes())
    audit_certificate(reports[positive], path, run("lake", "env", "lean", str(path)))
    ranges, rejected = {}, []
    for example, name, old, new, proof, diagnostic in cases:
        source = folder / f"{example}.lean"
        if example not in ranges:
            ranges[example] = declaration_ranges(source)
        changed, span = tamper(source.read_text(), ranges[example], name, old, new, proof)
        check_rejection(path, changed, span, proof, diagnostic)
        rejected.append({"example": example, "changed": name, "failed_at": proof})
    return positive, rejected


def main():
    update = "--update" in sys.argv[1:]
    if Path(sys.prefix).resolve() != (ROOT / ".venv-scaling").resolve():
        raise SystemExit("Use .venv-scaling/bin/python scripts/verify_fc.py")
    requirements = JAX / "python" / "requirements.txt"
    installed = run("uv", "pip", "freeze", "--python", sys.executable)
    packages = {line for line in installed.splitlines() if "==" in line}
    pinned = {line for line in requirements.read_text().splitlines()
              if line and not line.startswith("#")}
    if packages != pinned:
        raise RuntimeError(f"Dedicated environment differs from {requirements.relative_to(ROOT)}")
    manifest = parse_json((ROOT / "lake-manifest.json").read_text())
    mathlib_pin = next(p["rev"] for p in manifest["packages"] if p["name"] == "mathlib")
    mathlib_head = run("git", "-C", ".lake/packages/mathlib", "rev-parse", "HEAD").strip()
    if mathlib_head != mathlib_pin:
        raise RuntimeError("Installed mathlib differs from lake-manifest.json")
    # Certify imports its generator. Its generated certificates import JaxHPLean.Jax at runtime.
    tests_path = ROOT / "JaxHPLeanTest/Certificates.lean"
    modules = import_closure(ROOT, CERTIFIER, "JaxHPLean.Jax", "JaxHPLeanTest.Certificates")
    proofs = [ROOT / source(module) for module in modules] + [INVENTORY]
    for path in proofs:
        code = re.sub(r"/-.*?-/|--[^\n]*", "", path.read_text(), flags=re.S)
        if re.search(r"\b(sorry|admit|axiom|native_decide)\b", code):
            raise RuntimeError(f"Unapproved proof construct in {path}")
    print("Building the library and the certifier…", flush=True)
    run("lake", "build", "JaxHPLean", "scaling-certify")
    expected = re.findall(r"^#print axioms (\S+)", tests_path.read_text(), re.M)
    audit_axioms(run("lake", "env", "lean", str(tests_path)), expected)
    core = library_audit(run, "JaxHPLean")
    print(f"Axiom audit: {core['count']} declarations of JaxHPLean", flush=True)
    tests = run(sys.executable, "-m", "unittest", "discover", "-s", str(JAX / "python" / "tests"), "-v")
    print(tests, flush=True)

    output_dir = ROOT / ".build" / "fc"
    output_dir.mkdir(parents=True, exist_ok=True)
    kept_as = ((MANIFESTS, ".json"), (REPORTS, ".json"), (CERTIFICATES, ".lean"))
    records, reports, deep = [], {}, {}
    for name, (family, hyperparameters) in EXAMPLES.items():
        manifest_path, report_path, certificate = (
            output_dir / (name + end) for end in (".json", ".report.json", ".lean"))
        setup = adapt(family, hyperparameters)
        manifest_path.write_text(setup.to_json())
        # JSON in, JSON out. certify_file also checks that Lean echoes the manifest.
        report = certify_file(manifest_path, report_path, certificate)
        # The certificate that Lean checked in process also checks standalone.
        replay = run("lake", "env", "lean", str(certificate))
        audit_certificate(report, certificate, replay)
        reports[name] = report
        if len(report["manifest"]["layers"]) > 2:
            statuses = {v["constraint"]: v["status"] for v in report["verdicts"]}
            deep[name] = {c: statuses[c] for c in TRAINING}
            if not set(deep[name].values()) <= {"diagnostic", "unknown"}:
                raise RuntimeError(f"Unexpected training verdicts for {name}: {deep[name]}")
        for produced, (folder, suffix) in zip((manifest_path, report_path, certificate), kept_as):
            kept = folder / (name + suffix)
            if update:
                kept.write_text(produced.read_text())
            elif not kept.exists() or kept.read_bytes() != produced.read_bytes():
                raise RuntimeError(f"Stale checked-in file: {kept.relative_to(ROOT)}. "
                                   "Run verify_fc.py --update and review the change.")
        records.append({"example": name,
                        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                        "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
                        "certificate_sha256": hashlib.sha256(certificate.read_bytes()).hexdigest(),
                        "verdicts": {v["constraint"]: [v["verdict"], v["status"]]
                                     for v in report["verdicts"]}})
        print(f"PASS: {name}\n{summary(report)}\n", flush=True)
    for folder, suffix in kept_as:
        names = {name + suffix for name in EXAMPLES}
        extra = sorted(p.name for p in folder.iterdir()
                       if not p.name.startswith(".") and p.name not in names)
        if extra:
            raise RuntimeError(f"Files in {folder.relative_to(ROOT)} without an example: {extra}")

    # Negative control 1: a manifest outside the convention is rejected by Lean itself.
    bad = output_dir / "negative.manifest"
    doc = next(iter(reports.values()))["manifest"].copy()
    doc["optimizer"] = doc["optimizer"].copy()
    doc["optimizer"]["method"] = "adam"
    bad.write_text(json.dumps(doc))
    result = run_certifier(bad, output_dir / "negative.report")
    if (result.returncode != 2
            or "rejected manifest: unsupported optimizer method" not in result.stderr.splitlines()):
        raise RuntimeError(f"Expected unsupported optimizer method\n{result.stdout}{result.stderr}")
    positive, rejected = check_controls(output_dir, reports)

    discovered = (list((JAX / "python").rglob("*.py")) + list(FOLDER.glob("*"))
                  + [p for folder, _ in kept_as for p in folder.glob("*")])
    required = proofs + [ROOT / "scripts/audit.py", ROOT / "Audit/Axioms.lean",
                         Path(__file__).resolve(),
                         requirements, ROOT / "lean-toolchain", ROOT / "lake-manifest.json"]
    sources = required + [p for p in discovered if p.is_file()]
    record = {"verified_at": datetime.now(timezone.utc).isoformat(),
              "python": sys.version.split()[0], "jax": jax.__version__, "jaxlib": jaxlib.__version__,
              "devices": [str(d) for d in jax.devices()],
              "lean": run("lake", "env", "lean", "--version").strip(),
              "installed_python_packages": sorted(packages), "mathlib_commit": mathlib_head,
              "interface": "Python reads JAX traces, writes JSON manifests and reads JSON "
                           "reports. Lean writes the certificates.",
              "certificates": records, "unsupported_manifest_rejected": True,
              "allowed_axioms": ALLOWED_AXIOMS, "positive_control": positive,
              "declarations_audited": {"JaxHPLean": core["count"]},
              "tampered_certificates_rejected": len(rejected), "rejections": rejected,
              "deep_training_verdicts": deep,
              "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sorted(set(sources))}}
    (record_dir(ROOT) / "fc-verification.json").write_text(
        json.dumps(record, indent=2) + "\n")
    print("PASS: JAX networks read and certified by Lean, standalone replays, Python tests, "
          "negative controls")


if __name__ == "__main__":
    main()
