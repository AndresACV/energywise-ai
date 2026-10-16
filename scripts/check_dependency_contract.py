"""Check or regenerate the app export from the single authoritative uv lock."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
EXPORT_ARGS = [
    "uv",
    "export",
    "--locked",
    "--extra",
    "app",
    "--no-dev",
    "--no-emit-project",
    "--no-hashes",
    "--no-annotate",
    "--no-header",
]
HEADER = "# Generated from uv.lock: python scripts/check_dependency_contract.py --write\n"
FORBIDDEN = {"torch", "flwr", "mlflow", "ray", "pytest", "ruff", "pip-audit"}
# Reviewed advisories with no compatible fix. Each acceptance is bound to the exact
# locked versions it was reviewed against and fails closed once any of them change.
ACCEPTED_ADVISORIES = {
    # CVE-2026-49265 / GHSA-xpv3-w29h-x7cv: timing leak in the authorization-server
    # PKCE verifier comparison. EnergyWise only uses oauthlib as an OAuth client via
    # the SQL connector, which pins oauthlib<4.0.0 in its latest release.
    "PYSEC-2026-4114": {"oauthlib": "3.3.1", "databricks-sql-connector": "4.6.0"},
}


def export_requirements() -> str:
    result = subprocess.run(EXPORT_ARGS, cwd=ROOT, check=True, capture_output=True, text=True)
    return HEADER + result.stdout.replace("\r\n", "\n").rstrip() + "\n"


def validate_requirements(actual: str, expected: str) -> None:
    if actual.replace("\r\n", "\n") != expected.replace("\r\n", "\n"):
        raise ValueError("App requirements drift from uv.lock; regenerate with --write")
    entries = [line for line in actual.splitlines() if line.strip() and not line.startswith("#")]
    if not entries:
        raise ValueError("App requirements are empty")
    for entry in entries:
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([^ ;]+)(?: ; .+)?", entry)
        if not match or match[1].lower().replace("_", "-") in FORBIDDEN:
            raise ValueError(f"App export must contain only pinned runtime dependencies: {entry}")


def audit_requirements(exported: str) -> str:
    """Audit this platform's locked versions, mapping CPU Torch to its public release.

    PyPI advisory lookup rejects torch's upstream +cpu build label. The public
    version is the same Torch release, not a different installed package or an
    advisory waiver. Other local builds fail closed instead of being guessed.
    """
    lines = []
    for line in exported.splitlines():
        if not line or line.startswith("#"):
            continue
        requirement = Requirement(line)
        if requirement.marker is not None and not requirement.marker.evaluate():
            continue
        specifiers = list(requirement.specifier)
        if len(specifiers) != 1 or specifiers[0].operator != "==":
            raise ValueError("Audit requires exact locked versions")
        version = specifiers[0].version
        if "+" in version:
            if requirement.name != "torch" or not version.endswith("+cpu"):
                raise ValueError("Unrecognized local build cannot be audited automatically")
            version = version.removesuffix("+cpu")
        lines.append(f"{requirement.name}=={version}")
    return "\n".join(sorted(set(lines))) + "\n"


def accepted_advisory_args(requirements: str) -> list[str]:
    """Return pip-audit ignore flags, rejecting acceptances whose versions drifted."""
    locked = {}
    for line in requirements.splitlines():
        name, _, version = line.partition("==")
        locked[name.lower().replace("_", "-")] = version
    args = []
    for advisory, reviewed in ACCEPTED_ADVISORIES.items():
        for name, version in reviewed.items():
            if locked.get(name) != version:
                raise ValueError(
                    f"Accepted advisory {advisory} was reviewed for {name}=={version}; "
                    "re-review it against the new lock"
                )
        args += ["--ignore-vuln", advisory]
    return args


def audit() -> None:
    args = [*EXPORT_ARGS, "--extra", "ml", "--group", "security"]
    # --no-dev is removed so the acceptance tooling is also included in the audit.
    args.remove("--no-dev")
    result = subprocess.run(args, cwd=ROOT, check=True, capture_output=True, text=True)
    requirements = audit_requirements(result.stdout)
    with tempfile.TemporaryDirectory(prefix="energywise-audit-") as directory:
        path = Path(directory) / "requirements.txt"
        path.write_text(requirements, encoding="utf-8")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip_audit",
                "--strict",
                "--disable-pip",
                "--no-deps",
                *accepted_advisory_args(requirements),
                "-r",
                str(path),
            ],
            check=True,
            cwd=ROOT,
        )


def require_ml() -> None:
    """Fail instead of accepting a suite whose optional ML tests silently skipped."""
    for name in ("torch", "flwr", "mlflow", "streamlit"):
        importlib.import_module(name)
        print(f"Imported {name}=={importlib.metadata.version(name)}")
    print(f"Acceptance interpreter: {sys.executable}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the committed app export")
    parser.add_argument(
        "--require-ml", action="store_true", help="Import the full acceptance stack"
    )
    parser.add_argument(
        "--audit", action="store_true", help="Strictly audit locked acceptance dependencies"
    )
    args = parser.parse_args()
    expected = export_requirements()
    path = ROOT / "app/requirements.txt"
    if args.write:
        path.write_bytes(expected.encode("utf-8"))
    validate_requirements(path.read_text(encoding="utf-8"), expected)
    print("App requirements match the locked transitive runtime export")
    if args.require_ml:
        require_ml()
    if args.audit:
        audit()


if __name__ == "__main__":
    main()
