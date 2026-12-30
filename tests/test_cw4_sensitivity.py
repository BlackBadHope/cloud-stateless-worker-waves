#!/usr/bin/env python3
"""
CW4 tests: Sensitivity & crossover boundary analysis across all four pillars
(Client RAM, TPU E2E speedup inversion, DES spare-HBM OOM cliff & P95 queueing budgets,
and Pricing no-arbitrage boundaries), plus >=3 adversarial boundary cases.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import verify_engine_v3 as eng


def test_cw4_sensitivity_report_covers_all_four_crossover_boundaries() -> None:
    import sensitivity_analysis as sa

    rep = sa.compute_sensitivity_report()
    assert rep["ok"] is True

    # 1. Client RAM crossover thresholds
    ram = rep["client_ram_crossover"]
    assert ram["break_even_worker_mib_at_k32"] == pytest.approx(166.76 / 32.0, abs=0.01)
    assert ram["break_even_worker_mib_at_k100"] == pytest.approx(196.0 / 100.0, abs=0.01)
    assert ram["bare_python_20mib_crossover_k"] == 8
    assert ram["baseline_ro_always_cloud_wins"] is True

    # 2. TPU E2E speedup (<1.0x inversion) crossovers
    tpu = rep["tpu_e2e_crossover"]
    v5p_h = tpu["v5p_dense70b_median_horizon"]
    k_v5p = v5p_h["k_crossover_rho100"]
    assert k_v5p > 32
    assert v5p_h["speedup_at_k_minus_1_rho100"] < 1.0 <= v5p_h["speedup_at_k_rho100"]
    assert v5p_h["speedup_at_k32_rho100"] < 1.0

    moe_h = tpu["v6e_moe128b_median_horizon"]
    k_moe = moe_h["k_crossover_rho100"]
    assert 1 < k_moe <= 32
    assert moe_h["speedup_at_k_minus_1_rho100"] < 1.0 <= moe_h["speedup_at_k_rho100"]

    moe_priv = tpu["v6e_moe128b_long91_priv_bloat"]
    assert moe_priv["l_priv_inversion_rho100"] is not None
    assert moe_priv["speedup_at_inversion_rho100"] < 1.0

    # 3. DES spare-HBM OOM cliff & P95 queueing budget crossovers
    des = rep["des_hbm_and_queue_crossover"]
    cliffs = des["spare_hbm_oom_cliffs"]
    assert cliffs["v6e_dense70b_bf16"]["min_spare_frac_for_b1"] == pytest.approx(0.2172, abs=0.002)
    assert cliffs["v6e_dense70b_bf16"]["oom_at_15pct"] is True
    assert cliffs["v6e_moe128b_fp8"]["min_spare_frac_for_b1"] == pytest.approx(0.0847, abs=0.002)
    assert cliffs["v6e_moe128b_fp8"]["oom_at_15pct"] is False

    q_sweep = des["v6e_moe_peak15_k100_util_sweep"]
    assert len(q_sweep["points"]) >= 4
    p95s = [pt["p95_q98_s"] for pt in q_sweep["points"]]
    assert p95s[-1] > p95s[0]
    assert q_sweep["breaches_120s_budget"] is True
    assert q_sweep["breaches_300s_budget"] is True

    # 4. Pricing no-arbitrage boundaries
    pr = rep["pricing_arbitrage_crossover"]
    # Private-input-only discount breaks around 0.844 (c_sh * 3 = 0.15), while output discount breaks around 0.992
    assert 0.80 < pr["c_priv_break_even"] < 0.90
    assert 0.98 < pr["c_out_break_even"] < 1.0
    assert 0.98 < pr["joint_alpha_break_even"] < 1.0
    assert pr["c_sh_zero_discount_vs_t1_cached"] == pytest.approx(0.10, abs=1e-6)
    c_pre_sweep = pr["c_pre_sensitivity"]
    ratios = [row["min_dummy_reseller_vs_t1_direct_ratio"] for row in c_pre_sweep]
    assert ratios == sorted(ratios) and ratios[-1] > ratios[0] > 1.0


def test_cw4_adversarial_boundary_cases_flip_claims() -> None:
    """Explicitly exercises >=4 adversarial boundary cases where headline advantages flip."""
    import sensitivity_analysis as sa

    # Adversarial Case 1: Ultra-lightweight local workers flip client RAM ratio < 1.0
    # At 1.0 MiB/worker, local wins at K=100 (ratio < 1.0) and cloud only overtakes at K=272;
    # at 0.25 MiB/worker (in-process coroutines < 0.44 MiB/K cloud slope), cloud NEVER wins up to K=500.
    adv_ram_1mib = sa.find_ram_crossover(m_fixed_mib=0.0, m_worker_mib=1.0, k_max=500)
    assert adv_ram_1mib["ratio_at_k100"] < 1.0
    assert adv_ram_1mib["crossover_k"] == 272
    adv_ram_coro = sa.find_ram_crossover(m_fixed_mib=0.0, m_worker_mib=0.25, k_max=500)
    assert adv_ram_coro["crossover_k"] is None
    assert adv_ram_coro["ratio_at_k100"] < 1.0

    # Adversarial Case 2: Short horizon + bloated private shard flips TPU E2E speedup < 1.0x
    adv_tpu = sa.compute_e2e_point(
        eng.SPECS["v5p_dense70b_bf16"],
        steps=16,
        c0=16_000,
        delta=1_550,
        out_per_step=500,
        wave_l_shared=32_768,
        wave_l_priv=16_384,
        mfu=0.50,
    )
    assert adv_tpu["speedup_vs_sf_rho100_x"] < 1.0
    assert adv_tpu["speedup_vs_sf_rho85_x"] < 1.0

    # Adversarial Case 3: Dropping Sparse-MoE INT8 spare HBM just below 8.47% triggers OOM
    cliff = sa.compute_spare_hbm_cliff(eng.SPECS["v6e_moe128b_fp8"], 65_536, 8_192)
    c_frac = cliff["min_spare_frac_for_b1"]
    assert sa.compute_b_eff(eng.SPECS["v6e_moe128b_fp8"], c_frac - 0.005, 65_536, 8_192) == 0
    assert sa.compute_b_eff(eng.SPECS["v6e_moe128b_fp8"], c_frac + 0.005, 65_536, 8_192) >= 1

    # Adversarial Case 4: Even a 2% discount on private/output tokens breaks Proposition 1 no-arbitrage
    adv_pr = eng.evaluate_pricing_arbitrage(c_priv=0.98, c_out=0.98)
    assert adv_pr["no_arbitrage_pass"] is False
    assert adv_pr["min_dummy_reseller_vs_t1_direct_ratio"] < 1.0


def test_cw4_wired_into_verifier_summary_and_opsec_clean() -> None:
    import sensitivity_analysis as sa
    import verify_cloud_workers_paper as vcw

    rep = sa.compute_sensitivity_report()
    assert len(rep["adversarial_boundaries"]) >= 4

    rc = vcw.main()
    assert rc == 0
    summary = json.loads((REPO_DIR / "verification_summary.json").read_text(encoding="utf-8"))
    assert summary["ok"] is True
    assert summary["opsec_scan"]["leak_count"] == 0
    assert "sensitivity_analysis" in summary
    assert summary["sensitivity_analysis"]["ok"] is True
