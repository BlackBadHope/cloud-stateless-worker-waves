#!/usr/bin/env python3
"""CW2 tests: real OS process RSS/PSS measurement vs modeled RAM constants."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))


def test_cw2_live_process_ram_benchmark_and_model_comparison() -> None:
    import measure_client_ram as mcr

    report = mcr.run_ram_benchmark(worker_counts=(1, 2, 4), stream_counts=(32, 100))
    assert report["provenance"] == "MEASURED_OS_PROCESS"
    assert report["modeled_reference"]["provenance"] == "MODELED_ENGINEERING_ESTIMATE"

    sweeps = report["worker_sweeps"]
    assert [s["worker_count"] for s in sweeps] == [1, 2, 4]
    for s in sweeps:
        assert len(s["per_pid"]) == s["worker_count"]
        assert all(p["rss_mib"] > 1.0 for p in s["per_pid"])
        assert s["total_rss_mib"] > 1.0
        assert s["total_effective_mib"] > 1.0

    # Total memory must grow monotonically from 1 -> 4 live worker processes
    assert sweeps[2]["total_rss_mib"] > sweeps[0]["total_rss_mib"]
    assert sweeps[2]["total_effective_mib"] > sweeps[0]["total_effective_mib"]

    # Multiplexed coordinator measurements
    coord = report["coordinator_sweeps"]
    assert [c["stream_count"] for c in coord] == [32, 100]
    for c in coord:
        assert c["rss_mib"] > 1.0
        assert c["effective_mib"] > 1.0

    # Affine fit and honest modeled-vs-measured comparison
    fit = report["measured_worker_affine_fit"]
    assert fit["slope_mib_per_worker"] > 0.0
    comp = report["model_comparison"]
    assert "modeled_ratio_ro_vs_cloud_k32" in comp
    assert "modeled_ratio_ro_vs_cloud_k100" in comp
    assert "measured_extrapolated_ratio_k32" in comp
    assert "measured_extrapolated_ratio_k100" in comp
    assert isinstance(comp["matches_modeled_35x_85x"], bool)
    assert len(comp["assumption_note"]) > 20


def test_cw2_variant1_linux_smaps_rollup_parser_exact() -> None:
    import measure_client_ram as mcr

    sample_smaps = """\
55a1b2c3d000-7fff9a8b0000 ---p 00000000 00:00 0                          [rollup]
Rss:              102400 kB
Pss:               40960 kB
Pss_Dirty:         32768 kB
Shared_Clean:      61440 kB
Shared_Dirty:       8192 kB
Private_Clean:      8192 kB
Private_Dirty:     24576 kB
Referenced:        90000 kB
Anonymous:         32768 kB
"""
    parsed = mcr.parse_linux_smaps_rollup(sample_smaps)
    assert parsed["rss_mib"] == pytest.approx(100.0, rel=1e-6)
    assert parsed["pss_mib"] == pytest.approx(40.0, rel=1e-6)
    assert parsed["private_dirty_mib"] == pytest.approx(24.0, rel=1e-6)
    assert parsed["private_mib"] == pytest.approx(32.0, rel=1e-6)
    assert parsed["pss_mib"] <= parsed["rss_mib"]


def test_cw2_variant2_affine_fit_recovers_slope_intercept_and_rejects_degenerate() -> None:
    import measure_client_ram as mcr

    # Exact affine points: y = 780 + 160 * n
    fit = mcr.fit_affine_ram_model([(1, 940.0), (2, 1100.0), (4, 1420.0), (8, 2060.0)])
    assert fit["intercept_mib"] == pytest.approx(780.0, abs=1e-6)
    assert fit["slope_mib_per_worker"] == pytest.approx(160.0, abs=1e-6)
    assert fit["r2"] == pytest.approx(1.0, abs=1e-6)

    # Zero-overhead CoW intercept: y = 0 + 25 * n
    fit2 = mcr.fit_affine_ram_model([(1, 25.0), (5, 125.0)])
    assert fit2["intercept_mib"] == pytest.approx(0.0, abs=1e-6)
    assert fit2["slope_mib_per_worker"] == pytest.approx(25.0, abs=1e-6)

    # Degenerate (<2 distinct x values) must raise ValueError
    with pytest.raises(ValueError):
        mcr.fit_affine_ram_model([(2, 100.0), (2, 105.0)])


def test_cw2_variant3_self_process_memory_platform_honesty() -> None:
    import measure_client_ram as mcr

    mem = mcr.measure_process_memory(os.getpid())
    assert mem["pid"] == os.getpid()
    assert mem["provenance"] == "MEASURED_OS_PROCESS"
    assert mem["rss_mib"] > 1.0
    if sys.platform.startswith("linux"):
        if mem["pss_supported"]:
            assert mem["pss_mib"] is not None
            assert 0.5 < mem["pss_mib"] <= mem["rss_mib"] * 1.05
    elif sys.platform == "win32":
        # Windows does not expose Linux PSS via /proc; must never fabricate PSS
        assert mem["pss_supported"] is False
        assert mem["pss_mib"] is None
        assert mem["private_mib"] is not None and mem["private_mib"] > 1.0


def test_cw2_variant4_verifier_explicitly_labels_modeled_ram_provenance() -> None:
    from verify_engine_v3 import compute_client_scaling

    client = compute_client_scaling()
    assert client.get("provenance") == "MODELED_ENGINEERING_ESTIMATE"
