#!/usr/bin/env python3
"""
CW6 tests: GitHub Actions CI workflow validation for Python 3.12 and 3.13,
running verify_cloud_workers_paper.py and pytest with zero OPSEC leaks.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from verify_engine_v3 import run_opsec_scan


def _validate_ci_workflow(ci_path: Path) -> list[str]:
    errors: list[str] = []
    if not ci_path.is_file():
        return [f"Missing CI workflow file: {ci_path}"]
    text = ci_path.read_text(encoding="utf-8")
    if "push" not in text or "pull_request" not in text:
        errors.append("CI workflow must trigger on both push and pull_request")
    if "3.12" not in text or "3.13" not in text:
        errors.append("CI workflow matrix must include both Python 3.12 and 3.13")
    if not re.search(r"actions/checkout@", text):
        errors.append("CI workflow must use actions/checkout")
    if not re.search(r"actions/setup-python@", text):
        errors.append("CI workflow must use actions/setup-python")
    if "verify_cloud_workers_paper.py" not in text:
        errors.append("CI workflow must run python verify_cloud_workers_paper.py")
    if "pytest" not in text:
        errors.append("CI workflow must run pytest")
    if "contents: read" not in text:
        errors.append("CI workflow must declare least-privilege 'contents: read' permissions")
    return errors


def test_cw6_ci_workflow_exists_and_runs_verifier_and_pytest_on_py312_and_py313() -> None:
    ci_path = REPO_DIR / ".github" / "workflows" / "ci.yml"
    errors = _validate_ci_workflow(ci_path)
    assert errors == [], errors


def test_cw6_ci_workflow_opsec_clean_and_missing_file_rejected(tmp_path: Path) -> None:
    assert len(_validate_ci_workflow(tmp_path / "nonexistent.yml")) >= 1
    scan = run_opsec_scan()
    assert scan["leak_count"] == 0, scan["leaks"]
