#!/usr/bin/env python3
"""CW1 tests: empirical 2,357-call dataset provenance, recomputation, and class-of-bug guards."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest


REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))


def test_cw1_live_dataset_reproduces_section_62_claims() -> None:
    import empirical_bench_audit as eba

    res = eba.audit_empirical_dataset(REPO_DIR / "data" / "live_api_results")
    assert res["ok"] is True, res["errors"]
    assert res["status"] == "OK"

    # Exact call count & total spend from raw sanitized JSONL records
    assert res["protocol_a"]["total_runs"] == 360
    assert res["protocol_a"]["total_tasks"] == 180
    assert res["protocol_a"]["total_api_calls"] == 1877
    assert res["protocol_b"]["total_calls"] == 480
    assert res["combined"]["total_api_calls"] == 2357
    assert res["combined"]["total_usd"] == pytest.approx(5.85, abs=0.01)

    # LOC+SEC ITT pass rate 90.00% -> 98.33% (108/120 -> 118/120), Tango NI p < 1e-6, USD & latency ratios
    ls = res["loc_sec_itt"]
    assert ls["n"] == 120
    assert ls["sf_pass"] == 108
    assert ls["sl_pass"] == 118
    assert ls["sf_rate"] == pytest.approx(0.9000, abs=1e-4)
    assert ls["sl_rate"] == pytest.approx(0.9833, abs=1e-4)
    assert ls["b_sl_only"] == 11
    assert ls["c_sf_only"] == 1
    assert ls["tango_ni"]["p_one_sided"] < 1e-6
    assert ls["mcnemar_two_sided_p"] == pytest.approx(0.006348, abs=1e-5)
    assert ls["usd_ratio"] == pytest.approx(1.86, abs=0.01)
    assert ls["wall_speedup"] == pytest.approx(2.84, abs=0.01)

    # Complete API-OK LOC+SEC upper range
    ls_ok = res["loc_sec_api_ok"]
    assert ls_ok["n"] == 113
    assert ls_ok["usd_ratio"] == pytest.approx(1.97, abs=0.01)
    assert ls_ok["wall_speedup"] == pytest.approx(2.93, abs=0.01)

    # Truncations across all N=180 Protocol A tasks: 0/180 vs 20/180, exact McNemar p = 1.91e-6
    tr = res["truncations_all_n180"]
    assert tr["n_tasks"] == 180
    assert tr["sf_truncations"] == 20
    assert tr["sl_truncations"] == 0
    assert tr["mcnemar_two_sided_p"] == pytest.approx(2.0 * (0.5 ** 20), rel=1e-6)

    # Coupled mutations: stateful cheaper on USD (0.879x API-OK)
    assert res["coup_api_ok"]["n"] == 47
    assert res["coup_api_ok"]["usd_ratio"] == pytest.approx(0.879, abs=0.002)

    # Discrepancy transparency: documents n=120 LOC+SEC vs N=180 total Protocol A scope
    joined_notes = " ".join(res["discrepancy_notes"]).lower()
    assert "120" in joined_notes and "180" in joined_notes


def test_cw1_variant1_missing_dataset_fails_closed(tmp_path: Path) -> None:
    import empirical_bench_audit as eba

    res = eba.audit_empirical_dataset(tmp_path / "nonexistent")
    assert res["ok"] is False
    assert res["status"] == "MISSING_DATA"
    assert len(res["errors"]) >= 1


def test_cw1_variant2_unpaired_or_negative_records_rejected(tmp_path: Path) -> None:
    import empirical_bench_audit as eba

    pa = [
        {
            "task_id": "LOC-01",
            "stratum": "multi_file_localization",
            "topology": "SF",
            "ok": True,
            "passed": True,
            "api_calls": 4,
            "usd": -0.01,
            "wall_ms": 1000.0,
        },
        # Missing SL pair for LOC-01 and negative USD
    ]
    (tmp_path / "protocol_a_live_n180.jsonl").write_text(
        "\n".join(json.dumps(r) for r in pa) + "\n", encoding="utf-8"
    )
    (tmp_path / "protocol_b_live_n80.jsonl").write_text("", encoding="utf-8")

    res = eba.audit_empirical_dataset(tmp_path)
    assert res["ok"] is False
    assert res["status"] == "SCHEMA_ERROR"
    assert any("pair" in e.lower() or "negative" in e.lower() for e in res["errors"])


def test_cw1_variant3_dynamic_recomputation_on_synthetic_dataset(tmp_path: Path) -> None:
    """Proves auditor actually recomputes from JSONL rather than returning hardcoded metrics."""
    import empirical_bench_audit as eba

    pa_rows = []
    # 12 LOC+SEC paired tasks: SF passes 2/12, SL passes 12/12 -> b=10, c=0; SF USD=0.04, SL USD=0.01 (4.0x); wall 4000 vs 1000 (4.0x)
    for i in range(12):
        tid = f"LOC-{i+1:02d}"
        sf_pass = i < 2
        pa_rows.append({
            "task_id": tid,
            "stratum": "multi_file_localization",
            "topology": "SF",
            "ok": True,
            "passed": sf_pass,
            "api_calls": 5,
            "usd": 0.04,
            "wall_ms": 4000.0,
        })
        pa_rows.append({
            "task_id": tid,
            "stratum": "multi_file_localization",
            "topology": "SL",
            "ok": True,
            "passed": True,
            "api_calls": 3,
            "usd": 0.01,
            "wall_ms": 1000.0,
        })
    # 4 COUP tasks: SF USD=0.02, SL USD=0.04 -> ratio 0.50x
    for i in range(4):
        tid = f"COUP-{i+1:02d}"
        pa_rows.append({
            "task_id": tid,
            "stratum": "coupled_multi_hop_refactor",
            "topology": "SF",
            "ok": True,
            "passed": True,
            "api_calls": 2,
            "usd": 0.02,
            "wall_ms": 2000.0,
        })
        pa_rows.append({
            "task_id": tid,
            "stratum": "coupled_multi_hop_refactor",
            "topology": "SL",
            "ok": True,
            "passed": True,
            "api_calls": 4,
            "usd": 0.04,
            "wall_ms": 1000.0,
        })
    pb_rows = [
        {"incident_id": "PB-001", "arm": "A", "ok": True, "usd": 0.05, "live_proof_pass": True},
        {"incident_id": "PB-002", "arm": "B", "ok": True, "usd": 0.05, "live_proof_pass": True},
    ]
    (tmp_path / "protocol_a_live_n180.jsonl").write_text(
        "\n".join(json.dumps(r) for r in pa_rows) + "\n", encoding="utf-8"
    )
    (tmp_path / "protocol_b_live_n80.jsonl").write_text(
        "\n".join(json.dumps(r) for r in pb_rows) + "\n", encoding="utf-8"
    )

    res = eba.audit_empirical_dataset(tmp_path)
    assert res["ok"] is True, res["errors"]
    assert res["combined"]["total_api_calls"] == (12 * 8 + 4 * 6 + 2)
    assert res["loc_sec_itt"]["n"] == 12
    assert res["loc_sec_itt"]["b_sl_only"] == 10
    assert res["loc_sec_itt"]["c_sf_only"] == 0
    assert res["loc_sec_itt"]["mcnemar_two_sided_p"] == pytest.approx(2.0 * (0.5 ** 10), rel=1e-6)
    assert res["loc_sec_itt"]["usd_ratio"] == pytest.approx(4.0, rel=1e-6)
    assert res["loc_sec_itt"]["wall_speedup"] == pytest.approx(4.0, rel=1e-6)
    assert res["coup_api_ok"]["usd_ratio"] == pytest.approx(0.5, rel=1e-6)


def test_cw1_variant4_pii_or_secret_in_dataset_rejected(tmp_path: Path) -> None:
    import empirical_bench_audit as eba

    pa_rows = [
        {
            "task_id": "LOC-01",
            "stratum": "multi_file_localization",
            "topology": "SF",
            "ok": True,
            "passed": True,
            "api_calls": 3,
            "usd": 0.01,
            "wall_ms": 1000.0,
            "note": r"Z:\Users\leak\secret_key=AIzaSyDummyLeak1234567890",
        },
        {
            "task_id": "LOC-01",
            "stratum": "multi_file_localization",
            "topology": "SL",
            "ok": True,
            "passed": True,
            "api_calls": 3,
            "usd": 0.01,
            "wall_ms": 1000.0,
        },
    ]
    (tmp_path / "protocol_a_live_n180.jsonl").write_text(
        "\n".join(json.dumps(r) for r in pa_rows) + "\n", encoding="utf-8"
    )
    (tmp_path / "protocol_b_live_n80.jsonl").write_text(
        json.dumps({"incident_id": "PB-001", "arm": "A", "ok": True, "usd": 0.01, "live_proof_pass": True}) + "\n",
        encoding="utf-8",
    )

    res = eba.audit_empirical_dataset(tmp_path)
    assert res["ok"] is False
    assert res["status"] == "PII_ERROR"
