"""Usage: python -m scaling_frontend manifest.json --report report.json [--emit certificate.lean]

Sends a manifest to Lean, stores Lean's JSON report and prints its verdicts. `--emit`
also keeps the Lean certificate that was checked, for a standalone replay.
"""
import argparse
from pathlib import Path

from .certify import certify_file, summary


def main():
    parser = argparse.ArgumentParser(description="Ask Lean which constraints a declared setup meets")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--emit", type=Path)
    args = parser.parse_args()
    print(summary(certify_file(args.manifest, args.report, args.emit)))


if __name__ == "__main__":
    main()
