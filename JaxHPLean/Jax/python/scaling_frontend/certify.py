"""Ask Lean which constraints a declared setup meets. Python reads and writes JSON only.

The manifest is the whole input. Lean reads it, proves what it can about the
network and writes a JSON report. Python never writes Lean source, never decides
which theorems apply and never judges whether a manifest is valid.
"""
import subprocess
import tempfile
from pathlib import Path

from .protocol import ALLOWED_AXIOMS, parse_json

ROOT = Path(__file__).resolve().parents[4]


def run_certifier(manifest_path, report_path, emit_path=None):
    """Run `lake exe scaling-certify`. Returns the completed process.

    Exit status 0: every claim was proved. 1: Lean read the manifest but a
    claim failed. 2: Lean rejected the manifest.
    """
    args = ["lake", "exe", "scaling-certify", str(manifest_path), "--report", str(report_path)]
    if emit_path is not None:
        args += ["--emit", str(emit_path)]
    return subprocess.run(args, cwd=ROOT, text=True, capture_output=True)


def certify_file(manifest_path, report_path, emit_path=None):
    """Certify a manifest file and keep the report. Returns the report.

    Raises ValueError if Lean rejects the manifest, fails a claim, or read
    something different from what the file says.
    """
    manifest_path, report_path = Path(manifest_path).resolve(), Path(report_path).resolve()
    manifest = parse_json(manifest_path.read_text())
    report_path.unlink(missing_ok=True)  # never read the report of an earlier run
    done = run_certifier(manifest_path, report_path, emit_path and Path(emit_path).resolve())
    if done.returncode not in (0, 1) or not report_path.exists():
        raise ValueError((done.stderr + done.stdout).strip())
    report = parse_json(report_path.read_text())
    if sorted(report["allowed_axioms"]) != sorted(ALLOWED_AXIOMS):
        raise ValueError("the report and Python disagree on the allowed axioms")
    if report["manifest"] != manifest:
        raise ValueError("Lean read a different setup from the one in the manifest")
    if done.returncode != 0 or not report["checked"]:
        raise ValueError("Lean did not prove every claim:\n" + "\n".join(report["errors"]))
    return report


def certify(setup, emit_path=None):
    """Certify a `Setup` from `adapt`. Returns Lean's report as a dictionary."""
    with tempfile.TemporaryDirectory() as folder:
        manifest = Path(folder) / "manifest.json"
        manifest.write_text(setup.to_json())
        return certify_file(manifest, Path(folder) / "report.json", emit_path)


def summary(report):
    """The verdicts as a short table."""
    return "\n".join(f"{v['constraint']:22} {v['verdict']:8} {v['status']:11} {v['reason']}"
                     for v in report["verdicts"])
