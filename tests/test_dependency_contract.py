"""Dependency drift and credential-free CI contract regressions."""

import re
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def contract():
    return runpy.run_path(str(ROOT / "scripts/check_dependency_contract.py"))


def test_committed_app_requirements_are_the_locked_app_export(contract):
    expected = contract["export_requirements"]()
    contract["validate_requirements"]((ROOT / "app/requirements.txt").read_text(), expected)


@pytest.mark.parametrize(
    "bad", ["streamlit>=1.40", "streamlit==1.66.0\ntorch==2.14.1", "streamlit==1.66.0\n-e ."]
)
def test_floating_ml_and_local_requirements_are_rejected(contract, bad):
    with pytest.raises(ValueError):
        contract["validate_requirements"](bad, bad)


def test_export_drift_is_rejected(contract):
    with pytest.raises(ValueError, match="drift"):
        contract["validate_requirements"]("streamlit==1.65.0\n", "streamlit==1.66.0\n")


def test_platform_markers_remain_part_of_the_contract(contract):
    marker = "tzdata==2026.2 ; sys_platform == 'win32'\n"
    contract["validate_requirements"](marker, marker)
    with pytest.raises(ValueError, match="drift"):
        contract["validate_requirements"]("tzdata==2026.2\n", marker)


def test_ci_is_pinned_read_only_and_checks_full_ml_and_security():
    ci = (ROOT / ".github/workflows/ci.yml").read_text()
    assert "contents: read" in ci and "persist-credentials: false" in ci
    assert "pull_request_target" not in ci and "secrets." not in ci
    assert "databricks bundle deploy" not in ci
    uses = re.findall(r"uses: ([^\s]+)", ci)
    assert uses and all(re.search(r"@[0-9a-f]{40}$", action) for action in uses)
    for required in [
        "uv sync --locked --extra ml --extra app --group security",
        "--require-ml",
        "ruff check .",
        "pytest",
        "uv lock --check",
        "uv build --wheel",
        "pip-audit",
        "gitleaks",
        "--strict",
    ]:
        assert required in ci


def test_audit_uses_public_cpu_release_and_evaluates_platform_markers(contract):
    exported = "torch==2.14.1+cpu\nfoo==1.2 ; python_version < '2'\nrequests==2.34.2\n"
    assert contract["audit_requirements"](exported) == "requests==2.34.2\ntorch==2.14.1\n"
    with pytest.raises(ValueError, match="Unrecognized local"):
        contract["audit_requirements"]("torch==2.14.1+custom\n")
    with pytest.raises(ValueError, match="exact"):
        contract["audit_requirements"]("requests>=2\n")


def test_accepted_advisories_are_bound_to_reviewed_locked_versions(contract):
    reviewed = "databricks-sql-connector==4.6.0\noauthlib==3.3.1\n"
    assert contract["accepted_advisory_args"](reviewed) == ["--ignore-vuln", "PYSEC-2026-4114"]
    for drifted in [
        "databricks-sql-connector==4.7.0\noauthlib==3.3.1\n",
        "databricks-sql-connector==4.6.0\noauthlib==4.0.0\n",
        "databricks-sql-connector==4.6.0\n",
    ]:
        with pytest.raises(ValueError, match="re-review"):
            contract["accepted_advisory_args"](drifted)
