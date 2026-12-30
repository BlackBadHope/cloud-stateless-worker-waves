#!/usr/bin/env python3
"""CW7 tests: benchmark collection harness, genuine capture-level provenance, honesty disclosures, and OPSEC."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from empirical_bench_audit import DATASET_SECRET_PATTERNS

BENCH_DIR = REPO_DIR / "benchmarks" / "stateless_fanout_bench"
DATA_DIR = REPO_DIR / "data" / "live_api_results"

EXPECTED_PA_SHA256 = "117cf500a4b705f1e2e81fa02a612deaa7a04c05fb5fbfc26aa2426703663088"
EXPECTED_PB_SHA256 = "ade79417237dbf4a1d2a76090f5289314f17423c833b4cbff1c039bf58624d3f"
EXPECTED_PRECHECK_SHAS = {
    "protocol_a_precheck.json": "bf565b86c2c6cb60988ccf0a8a53e0652565010cfd0cdc743c68eea913734a6e",
    "protocol_b_precheck.json": "cbd4688d20819204265134f92e5fb9117713dc547db2a9715cbc4d5b0467c6c5",
    "live_public_api_full_audit.json": "f77f930462a770a1342b5fe43287c2d5d7ab6e9b79f0300fa8ae33a459191da3",
}

INTERNAL_CODENAME_PATTERNS = [
    r"\bbkmz\b",
    r"\bmedor\b",
    r"\bsubnetops\b",
    r"\bish50\b",
    r"\bpantheon\b",
    r"\buroboros\b",
    r"\bnodeny\b",
    r"\bneon[_ ]studio\b",
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_cw7_harness_bundled_and_unit_tests_pass() -> None:
    required_files = [
        "__init__.py",
        "adapters.py",
        "protocol.py",
        "stats.py",
        "tasks_manifest.json",
        "test_bench.py",
    ]
    for fname in required_files:
        assert (BENCH_DIR / fname).is_file(), f"Missing harness file: {BENCH_DIR / fname}"

    bench_parent = str(BENCH_DIR.parent)
    if bench_parent not in sys.path:
        sys.path.insert(0, bench_parent)

    spec = importlib.util.spec_from_file_location("cw7_loaded_test_bench", BENCH_DIR / "test_bench.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    test_fns = [getattr(mod, name) for name in sorted(dir(mod)) if name.startswith("test_") and callable(getattr(mod, name))]
    assert len(test_fns) >= 9, f"Expected >=9 harness unit tests, found {len(test_fns)}"
    for fn in test_fns:
        fn()


def test_cw7_future_run_telemetry_provenance_contract() -> None:
    bench_parent = str(BENCH_DIR.parent)
    if bench_parent not in sys.path:
        sys.path.insert(0, bench_parent)

    from stateless_fanout_bench.adapters import DeterministicReplayAdapter
    from stateless_fanout_bench.protocol import RunTelemetry, TaskSpec, TaskStratum, build_factorial_matrix

    # Deterministic replay adapter must keep replay_only=True and never fabricate live request IDs/timestamps
    adapter = DeterministicReplayAdapter()
    cell = build_factorial_matrix()[0]
    task = TaskSpec("LOC-01", TaskStratum.MULTI_FILE_LOCALIZATION, 1, 24, "pytest", "smoke")
    replay_rec = adapter.execute(task, cell)
    assert replay_rec.replay_only is True
    assert replay_rec.timestamp_utc is None
    assert replay_rec.provider_request_id is None
    assert replay_rec.model_version == cell.model_id
    replay_rec.require_live_provenance()  # Allowed for replay_only=True

    # Live (replay_only=False) telemetry MUST fail closed if timestamp_utc, model_version, or provider_request_id is absent
    live_missing = RunTelemetry(
        task_id="LOC-01",
        cell_id=cell.cell_id,
        seed=0,
        uncached_input_tokens=1000,
        cached_input_tokens=0,
        cache_write_tokens=0,
        output_tokens=100,
        peak_ctx_tokens=1100,
        coordinator_peak_ctx_tokens=200,
        wall_ms=1000.0,
        passed=True,
        replay_only=False,
    )
    with pytest.raises(ValueError):
        live_missing.require_live_provenance()

    # Non-UTC or malformed timestamp must also be rejected
    live_bad_ts = RunTelemetry(
        task_id="LOC-01",
        cell_id=cell.cell_id,
        seed=0,
        uncached_input_tokens=1000,
        cached_input_tokens=0,
        cache_write_tokens=0,
        output_tokens=100,
        peak_ctx_tokens=1100,
        coordinator_peak_ctx_tokens=200,
        wall_ms=1000.0,
        passed=True,
        replay_only=False,
        timestamp_utc="not-a-timestamp",
        model_version="gemini-3.8-flash",
        provider_request_id="req-abc-123",
    )
    with pytest.raises(ValueError):
        live_bad_ts.require_live_provenance()

    # Complete live provenance passes validation and serializes via to_dict()
    live_ok = RunTelemetry(
        task_id="LOC-01",
        cell_id=cell.cell_id,
        seed=0,
        uncached_input_tokens=1000,
        cached_input_tokens=0,
        cache_write_tokens=0,
        output_tokens=100,
        peak_ctx_tokens=1100,
        coordinator_peak_ctx_tokens=200,
        wall_ms=1000.0,
        passed=True,
        replay_only=False,
        timestamp_utc="2026-12-08T04:36:52Z",
        model_version="gemini-3.8-flash",
        provider_request_id="req-abc-123",
    )
    live_ok.require_live_provenance()
    as_map = live_ok.to_dict()
    assert as_map["timestamp_utc"] == "2026-12-08T04:36:52Z"
    assert as_map["model_version"] == "gemini-3.8-flash"
    assert as_map["provider_request_id"] == "req-abc-123"


def test_cw7_manifest_provenance_prechecks_and_historical_immutability() -> None:
    manifest_path = DATA_DIR / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Genuine capture-level provenance fields
    assert manifest.get("model_id") == "gemini-3.8-flash"
    assert manifest.get("model_version") == "gemini-3.8-flash"
    assert manifest.get("date_collected") == "2026-12-08"

    window = manifest.get("capture_window_utc")
    assert isinstance(window, dict)
    assert window.get("start") == "2026-12-08T04:36:52Z"
    assert window.get("end") == "2026-12-08T07:06:13Z"

    harness_rel = manifest.get("harness_path")
    assert harness_rel == "benchmarks/stateless_fanout_bench"
    assert (REPO_DIR / harness_rel).is_dir()

    # Explicit honesty flags: raw JSONL did NOT persist per-call timestamps, request_ids, or per-row model_version
    assert manifest.get("per_call_timestamps_recorded") is False
    assert manifest.get("provider_request_ids_recorded") is False
    assert manifest.get("per_call_model_version_recorded") is False
    assert manifest.get("historical_jsonl_immutable") is True

    # Precheck and full-audit artifacts must be bundled and SHA-256 verified
    aux_entries = manifest.get("precheck_and_audit_files", [])
    by_name = {e["name"]: e for e in aux_entries}
    for fname, expected_sha in EXPECTED_PRECHECK_SHAS.items():
        assert fname in by_name, f"Missing {fname} in manifest.precheck_and_audit_files"
        fpath = DATA_DIR / fname
        assert fpath.is_file(), f"Missing provenance file: {fpath}"
        parsed = json.loads(fpath.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict)
        actual_sha = _sha256(fpath)
        assert actual_sha == expected_sha
        assert by_name[fname]["sha256"] == actual_sha

    # Historical JSONL logs must remain byte-identical and unfabricated
    pa_path = DATA_DIR / "protocol_a_live_n180.jsonl"
    pb_path = DATA_DIR / "protocol_b_live_n80.jsonl"
    assert _sha256(pa_path) == EXPECTED_PA_SHA256
    assert _sha256(pb_path) == EXPECTED_PB_SHA256

    for p in (pa_path, pb_path):
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            assert "timestamp_utc" not in row
            assert "request_id" not in row
            assert "provider_request_id" not in row


def test_cw7_docs_disclose_harness_and_raw_log_limitations() -> None:
    doc_paths = [
        REPO_DIR / "paper.md",
        REPO_DIR / "main.tex",
        REPO_DIR / "README.md",
    ]
    for path in doc_paths:
        text = path.read_text(encoding="utf-8")
        assert re.search(r"stateless\\?_fanout\\?_bench", text), f"{path.name}: missing bundled harness reference"
        assert "2026-12-08" in text, f"{path.name}: missing genuine capture date 2026-12-08"
        assert "gemini-3.8-flash" in text, f"{path.name}: missing model_version gemini-3.8-flash"
        assert re.search(r"timestamp", text, re.IGNORECASE), f"{path.name}: missing per-call timestamp disclosure"
        assert re.search(r"request\\?_id", text, re.IGNORECASE), f"{path.name}: missing provider request_id disclosure"
        assert re.search(
            r"(not\s+(?:persisted|recorded|logged)|absent\s+from|were\s+not\s+(?:persisted|recorded|logged))",
            text,
            re.IGNORECASE,
        ), f"{path.name}: missing explicit statement that per-call timestamps / request_ids were not recorded"


def test_cw7_opsec_zero_leaks_across_harness_and_provenance_files() -> None:
    assert BENCH_DIR.is_dir(), "Missing benchmarks/stateless_fanout_bench"
    for fname in EXPECTED_PRECHECK_SHAS:
        assert (DATA_DIR / fname).is_file(), f"Missing {fname}"

    patterns = list(DATASET_SECRET_PATTERNS) + INTERNAL_CODENAME_PATTERNS
    scan_files = [
        p
        for root in (BENCH_DIR, DATA_DIR)
        for p in sorted(root.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    ]
    assert len(scan_files) >= 12

    leaks: list[str] = []
    for path in scan_files:
        text = path.read_text(encoding="utf-8", errors="replace")
        for pat in patterns:
            m = re.search(pat, text, flags=re.IGNORECASE)
            if m:
                leaks.append(f"{path.relative_to(REPO_DIR)}: matched {pat!r} -> {m.group(0)!r}")
    assert leaks == [], f"OPSEC leaks detected: {leaks}"
