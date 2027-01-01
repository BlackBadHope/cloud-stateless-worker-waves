#!/usr/bin/env python3
"""
Verifier hardening regression tests for two P2 findings:
1. verify_engine_v3.run_opsec_scan() must skip cache/VCS dirs (.pytest_cache,
   .git, .venv, venv, __pycache__, .mypy_cache, .ruff_cache) while continuing
   to scan .github/, keeping verification_summary.json byte-identical before
   and after pytest runs.
2. measure_client_ram._wait_ready() must enforce timeout_s on hung or partial
   child stdout instead of blocking indefinitely in readline().
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import measure_client_ram as mcr
import verify_engine_v3 as ve3

SKIP_DIRS = frozenset({
    ".pytest_cache",
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".ruff_cache",
})
SKIP_NAMES = frozenset({
    "verify_cloud_workers_paper.py",
    "verify_engine.py",
    "verify_engine_v3.py",
    "verification_summary.json",
})
SCAN_SUFFIXES = frozenset({".md", ".tex", ".bib", ".svg", ".txt", ".yml", ".yaml", ".cff"})


def _cleanup_proc(proc: subprocess.Popen[str]) -> None:
    try:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=5.0)
    finally:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass


def test_opsec_scan_skips_cache_and_vcs_dirs_but_scans_github(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "paper.md").write_text("# Clean Paper\nAll clean.\n", encoding="utf-8")
    gh_workflow = tmp_path / ".github" / "workflows" / "ci.yml"
    gh_workflow.parent.mkdir(parents=True, exist_ok=True)
    gh_workflow.write_text("name: Clean CI\n", encoding="utf-8")

    monkeypatch.setattr(ve3, "PAPER_DIR", tmp_path)

    baseline = ve3.run_opsec_scan()
    assert baseline["scanned_files"] == 2
    assert baseline["leak_count"] == 0

    # Populate cache and VCS directories with scannable extensions + forbidden IP
    cache_files = [
        tmp_path / ".pytest_cache" / "README.md",
        tmp_path / ".git" / "README.md",
        tmp_path / ".venv" / "notes.txt",
        tmp_path / "venv" / "notes.txt",
        tmp_path / "__pycache__" / "notes.txt",
        tmp_path / ".mypy_cache" / "notes.txt",
        tmp_path / ".ruff_cache" / "notes.txt",
        tmp_path / "nested" / "__pycache__" / "notes.md",
    ]
    for path in cache_files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("internal ip 192.168.1.10\n", encoding="utf-8")

    after_caches = ve3.run_opsec_scan()
    assert after_caches["scanned_files"] == 2
    assert after_caches["leak_count"] == 0

    # .github/ MUST still be scanned and catch leaks
    gh_workflow.write_text("name: Leak CI\n# 192.168.1.10\n", encoding="utf-8")
    with_gh_leak = ve3.run_opsec_scan()
    assert with_gh_leak["scanned_files"] == 2
    assert with_gh_leak["leak_count"] == 1
    assert ".github" in with_gh_leak["leaks"][0]["file"]


def test_opsec_scan_repo_matches_summary_without_pytest_cache() -> None:
    expected = [
        p
        for p in sorted(REPO_DIR.rglob("*"))
        if not p.is_dir()
        and not any(part in SKIP_DIRS for part in p.relative_to(REPO_DIR).parts)
        and p.name not in SKIP_NAMES
        and p.suffix.lower() in SCAN_SUFFIXES
    ]

    scan = ve3.run_opsec_scan()
    assert scan["leak_count"] == 0, scan["leaks"]
    assert scan["scanned_files"] == len(expected)

    summary = json.loads((REPO_DIR / "verification_summary.json").read_text(encoding="utf-8"))
    assert summary["opsec_scan"]["leak_count"] == 0
    assert summary["opsec_scan"]["scanned_files"] == len(expected)
    assert summary["opsec_scan"]["scanned_files"] == scan["scanned_files"]


def test_wait_ready_enforces_timeout_on_hung_child() -> None:
    code = (
        "import sys, time\n"
        "time.sleep(3.0)\n"
        "sys.stdout.write('READY late\\n')\n"
        "sys.stdout.flush()\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            mcr._wait_ready(proc, timeout_s=0.3)
        elapsed = time.monotonic() - t0
        assert elapsed < 1.5, f"_wait_ready blocked for {elapsed:.2f}s instead of timing out near 0.3s"
    finally:
        _cleanup_proc(proc)


def test_wait_ready_enforces_timeout_on_partial_line_hung_child() -> None:
    code = (
        "import sys, time\n"
        "sys.stdout.write('REA')\n"
        "sys.stdout.flush()\n"
        "time.sleep(3.0)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            mcr._wait_ready(proc, timeout_s=0.3)
        elapsed = time.monotonic() - t0
        assert elapsed < 1.5, f"_wait_ready blocked for {elapsed:.2f}s on partial stdout"
    finally:
        _cleanup_proc(proc)


def test_wait_ready_accepts_ready_and_rejects_bad_or_eof_line() -> None:
    ok_proc = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdout.write('READY 42\\n'); sys.stdout.flush()"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert mcr._wait_ready(ok_proc, timeout_s=5.0) == "READY 42"
    finally:
        _cleanup_proc(ok_proc)

    bad_proc = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdout.write('ERROR boom\\n'); sys.stdout.flush()"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        with pytest.raises(RuntimeError):
            mcr._wait_ready(bad_proc, timeout_s=5.0)
    finally:
        _cleanup_proc(bad_proc)

    eof_proc = subprocess.Popen(
        [sys.executable, "-c", "pass"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        with pytest.raises(RuntimeError):
            mcr._wait_ready(eof_proc, timeout_s=5.0)
    finally:
        _cleanup_proc(eof_proc)
