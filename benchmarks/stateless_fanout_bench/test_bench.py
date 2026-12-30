from __future__ import annotations

import json
import sys
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parent.parent
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from stateless_fanout_bench.adapters import DeterministicReplayAdapter, OfficialAPIAdapter
from stateless_fanout_bench.protocol import TaskSpec, TaskStratum, build_factorial_matrix
from stateless_fanout_bench.stats import bootstrap_ci, holm_bonferroni, mcnemar_exact_p, wilcoxon_signed_rank_z


def test_factorial_matrix_is_exact_2x2x2x2():
    cells = build_factorial_matrix()
    assert len(cells) == 16
    assert len({c.cell_id for c in cells}) == 16


def test_manifest_stratification_includes_stateful_negative_controls():
    mpath = Path(__file__).with_name("tasks_manifest.json")
    data = json.loads(mpath.read_text(encoding="utf-8"))
    assert data["total_tasks"] == 180
    counts: dict[str, int] = {}
    for t in data["tasks"]:
        counts[t["stratum"]] = counts.get(t["stratum"], 0) + 1
    assert counts == {
        "multi_file_localization": 60,
        "security_invariant_audit": 60,
        "coupled_multi_hop_refactor": 60,
    }


def test_statistical_primitives_accuracy():
    assert abs(mcnemar_exact_p(10, 0) - 0.001953125) < 1e-9
    assert mcnemar_exact_p(0, 0) == 1.0
    z, p = wilcoxon_signed_rank_z([10, 20, 30, 40, 50, 60, 70, 80])
    assert z > 2.4 and p < 0.02
    mean, lo, hi = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert lo < mean < hi
    adj = holm_bonferroni([0.01, 0.04, 0.03, 0.20])
    assert adj == [0.04, 0.09, 0.09, 0.2]


def test_replay_adapter_enforces_replay_only_flag():
    adapter = DeterministicReplayAdapter()
    cells = build_factorial_matrix()
    task = TaskSpec("LOC-01", TaskStratum.MULTI_FILE_LOCALIZATION, 1, 28, "pytest", "smoke")
    r_sf = adapter.execute(task, cells[2])   # stateful, raw, cached
    r_sl = adapter.execute(task, cells[8])   # stateless, raw, uncached
    assert r_sf.replay_only is True and r_sl.replay_only is True
    assert r_sl.coordinator_peak_ctx_tokens < r_sf.coordinator_peak_ctx_tokens
    assert r_sl.effective_billing_tokens() < r_sf.effective_billing_tokens()


def test_official_api_adapter_fails_closed_without_key():
    api = OfficialAPIAdapter("google-genai", "GEMINI_API_KEY")
    cells = build_factorial_matrix()
    task = TaskSpec("LOC-01", TaskStratum.MULTI_FILE_LOCALIZATION, 1, 28, "pytest", "smoke")
    try:
        api.execute(task, cells[0])
        assert False, "expected RuntimeError"
    except RuntimeError as e:
        assert "GEMINI_API_KEY" in str(e)


def test_paired_non_inferiority_powered_at_n120():
    from stateless_fanout_bench.stats import paired_non_inferiority_z
    # Parity on n=120 with 8% discordant pairs (5 SL-only, 5 SF-only) clears 8 pp margin at p < 0.0125
    diff, z, p = paired_non_inferiority_z(120, 5, 5, margin=0.08)
    assert diff == 0.0 and z > 2.5 and p < 0.01


def test_tango_non_inferiority_constrained_score():
    from stateless_fanout_bench.stats import tango_non_inferiority_z
    # Parity (9 SL-only, 9 SF-only out of 120 => p_disc=0.15) clears delta_NI=0.109 at alpha_min=0.0125
    diff, z, p = tango_non_inferiority_z(120, 9, 9, margin=0.109)
    assert diff == 0.0 and z > 2.5 and p < 0.0125


def test_wilcoxon_tie_variance_correction():
    # Identical absolute magnitudes reduce variance via -sum(t^3 - t)/48, increasing |Z| vs uncorrected formula
    diffs = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0]
    z, p = wilcoxon_signed_rank_z(diffs)
    # Uncorrected sigma = sqrt(8*9*17/24) = sqrt(51) = 7.1414 -> Z_uncorr = (36-18)/7.1414 = 2.5205
    # Tie-corrected sigma = sqrt(51 - (210 + 6)/48) = sqrt(46.5) = 6.8191 -> Z_corr = 18/6.8191 = 2.6396
    assert abs(z - 2.6396) < 1e-3 and p < 0.01


def test_tango_strict_margin_sensitivity_loc_sec():
    from stateless_fanout_bench.stats import tango_non_inferiority_z
    # Live LOC+SEC API-OK (n=113, b=5 SL-only, c=1 SF-only) clears strict delta=0.05 and delta=0.025
    d05, z05, p05 = tango_non_inferiority_z(113, 5, 1, margin=0.05)
    d025, z025, p025 = tango_non_inferiority_z(113, 5, 1, margin=0.025)
    assert d05 == 0.0354 and z05 > 2.9 and p05 < 0.002
    assert d025 == 0.0354 and z025 > 2.3 and p025 < 0.01
