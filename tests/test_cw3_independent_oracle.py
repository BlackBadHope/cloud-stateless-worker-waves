#!/usr/bin/env python3
"""
CW3 tests: Independent closed-form oracle checks, real-engine adversarial counterexamples,
and mutation resistance proving intentional formula breaks fail tests.
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import verify_engine_v3 as eng
from verify_parity_v4 import check_algebraic_zero_arbitrage


def _assert_client_ram_independent_oracle() -> None:
    """Closed-form hand-derived expected values (zero calls to engine formulas for expecteds).
    M_cloud(K) = 140 + 12 + 0.08*K + ceil(K/100)*1.0 + 0.35*K
      K=32:  152 + 2.56 + 1.0 + 11.20 = 166.76 MiB
      K=100: 152 + 8.00 + 1.0 + 35.00 = 196.00 MiB
      K=500: 152 + 40.0 + 5.0 + 175.0 = 372.00 MiB
    M_RO(100) = 780 + 100*160 = 16,780.0 MiB
    M_RW(100) = 180 + 100*600 = 60,180.0 MiB
    """
    assert eng.cloud_client_ram_mib(32) == pytest.approx(166.76, abs=1e-9)
    assert eng.cloud_client_ram_mib(100) == pytest.approx(196.00, abs=1e-9)
    assert eng.cloud_client_ram_mib(500) == pytest.approx(372.00, abs=1e-9)
    assert eng.local_ro_shared_ram_mib(100) == pytest.approx(16780.0, abs=1e-9)
    assert eng.local_rw_ide_ram_mib(100) == pytest.approx(60180.0, abs=1e-9)


def _assert_tpu_roofline_independent_oracle() -> None:
    """Closed-form hand-derived expected values for 4x TPU v5p Dense-70B BF16 at (0, 65536):
      total_hbm_gib = 4 * 95 = 380.0 GiB
      weights_gib   = 140e9 / 2^30 = 130.38516044616699 GiB
      kv_pool_gib   = 380.0 - 130.38516044616699 - 16.0 = 233.614839553833 GiB
      priv_gib      = 65536 * 327680 / 2^30 = 20.0 GiB
      b_max         = floor(233.614839553833 / 20.0) = 11
      step_hbm_gb   = 140.0 + 11 * (65536 * 327680 / 1e9) = 376.22320128 GB
      bw_eff        = 0.75 * 4 * 2765.0 = 8295.0 GB/s
      t_hbm_ms      = (376.22320128 / 8295.0) * 1000 = 45.35541908137432 ms
      step_ms       = 45.35541908137432 + 0.35 = 45.70541908137432 ms -> 45.71 ms
      agg_tok_s     = 11 / 0.04570541908137432 = 240.671679 -> 240.7 tok/s
    """
    r = eng.decode_dual_roofline(eng.SPECS["v5p_dense70b_bf16"], 0, 65_536)
    assert r["b_max"] == 11
    assert r["step_time_ms"] == pytest.approx(45.71, abs=0.01)
    assert r["agg_decode_tok_s"] == pytest.approx(240.7, abs=0.1)
    assert r["bottleneck"] == "HBM_BW"

    # 8x TPU v6e Dense-70B BF16 at 346,224 tokens hits OOM (b_max == 0):
    # kv_pool = 250 - 130.385 - 16 = 103.615 GiB < 346224 * 327680 / 2^30 = 105.659 GiB
    r_oom = eng.decode_dual_roofline(eng.SPECS["v6e_dense70b_bf16"], 0, 346_224)
    assert r_oom["b_max"] == 0
    assert r_oom["bottleneck"] == "OOM"


def _assert_prefill_flops_independent_oracle() -> None:
    """Exact closed-form FLOPs for v5p Dense-70B (80L, d=8192) at P=65536, delta=8192:
      ffn  = 2 * 70e9 * 8192 = 1_146_880_000_000_000
      attn = 4 * 80 * 8192 * 8192 * (65536 + 4096) = 85 * 2^44 = 1_495_335_813_775_360
      sum  = 2_642_215_813_775_360
    """
    flops = eng.prefill_chunk_flops(eng.SPECS["v5p_dense70b_bf16"], 65_536, 8_192)
    assert flops == pytest.approx(2_642_215_813_775_360.0, rel=1e-12)


def _assert_wave_cost_independent_oracle() -> None:
    """Exact closed-form Eq. (4) check at K=8, L_sh=24, L_priv=8, B_out=2, B_thought=0, r_out=5:
      C_wave   = 1.0*24 + 0.002*5*24 + 7*0.05*24 + 8*(1.0*8 + 1.0*5*2)
               = 24.0 + 0.24 + 8.4 + 144.0 = 176.64
      C_direct = 8*(8 + 5*2) = 144.0
    """
    c_wave = eng.compute_wave_cost(8, 24.0, [8.0] * 8, [2.0] * 8, [0.0] * 8)
    c_dir = eng.compute_t1_direct_cost([8.0] * 8, [2.0] * 8, [0.0] * 8)
    assert c_wave == pytest.approx(176.64, abs=1e-9)
    assert c_dir == pytest.approx(144.0, abs=1e-9)


def test_cw3_independent_closed_form_oracles() -> None:
    _assert_client_ram_independent_oracle()
    _assert_tpu_roofline_independent_oracle()
    _assert_prefill_flops_independent_oracle()
    _assert_wave_cost_independent_oracle()


def test_cw3_adversarial_counterexamples_invoke_real_verifier_engine() -> None:
    """Every adversarial counterexample calls the real verifier pricing engine (>=5 variants)."""
    # Baseline passes both engine and algebraic gate
    base = eng.evaluate_pricing_arbitrage()
    assert base["no_arbitrage_pass"] is True
    assert check_algebraic_zero_arbitrage(base)["pass"] is True

    # Variant 1: c_priv=0.70, c_out=0.70 opens dummy-prefix arbitrage
    v1 = eng.evaluate_pricing_arbitrage(c_priv=0.70, c_out=0.70)
    assert v1["min_dummy_reseller_vs_t1_direct_ratio"] < 1.0
    assert v1["no_arbitrage_pass"] is False
    assert check_algebraic_zero_arbitrage(v1)["pass"] is False

    # Variant 2: private-input-only discount (c_priv=0.70, c_out=1.00)
    v2 = eng.evaluate_pricing_arbitrage(c_priv=0.70, c_out=1.00)
    assert v2["min_dummy_reseller_vs_t1_direct_ratio"] < 1.0
    assert v2["no_arbitrage_pass"] is False
    assert check_algebraic_zero_arbitrage(v2)["pass"] is False

    # Variant 3: output-only discount (c_priv=1.00, c_out=0.80)
    v3 = eng.evaluate_pricing_arbitrage(c_priv=1.00, c_out=0.80)
    assert v3["min_dummy_reseller_vs_t1_direct_ratio"] < 1.0
    assert v3["no_arbitrage_pass"] is False
    assert check_algebraic_zero_arbitrage(v3)["pass"] is False

    # Variant 4: omitting thought-token billing opens thought-hiding arbitrage
    v4 = eng.evaluate_pricing_arbitrage(bill_thoughts_in_wave=False)
    assert v4["thought_hiding_vs_t1_ratio"] < 1.0
    assert v4["no_arbitrage_pass"] is False
    assert check_algebraic_zero_arbitrage(v4)["pass"] is False

    # Variant 5: zero prefix charge + zero storage rent breaks strict >1.0 non-dominance
    v5 = eng.evaluate_pricing_arbitrage(c_pre=0.0, c_sh=0.0, c_store_per_min=0.0)
    assert v5["min_dummy_reseller_vs_t1_direct_ratio"] <= 1.0
    assert v5["no_arbitrage_pass"] is False
    assert check_algebraic_zero_arbitrage(v5)["pass"] is False


def test_cw3_mutation_resistance_broken_formulas_fail_oracle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Proves intentional formula corruptions are caught by our independent oracles."""
    # Mutation 1: corrupt client RAM stream constant
    with monkeypatch.context() as m:
        m.setattr(eng, "THIN_STREAM_MIB", 0.10)
        with pytest.raises(AssertionError):
            _assert_client_ram_independent_oracle()

    # Mutation 2: corrupt TPU TP AllReduce overhead
    with monkeypatch.context() as m:
        broken_v5p = dataclasses.replace(eng.SPECS["v5p_dense70b_bf16"], tp_allreduce_ms_per_step=5.0)
        m.setitem(eng.SPECS, "v5p_dense70b_bf16", broken_v5p)
        with pytest.raises(AssertionError):
            _assert_tpu_roofline_independent_oracle()

    # Mutation 3: drop quadratic attention FLOPs from prefill_chunk_flops
    with monkeypatch.context() as m:
        m.setattr(
            eng,
            "prefill_chunk_flops",
            lambda spec, prefix_len, delta_len: 2.0 * (spec.active_params_b * 1e9) * delta_len * spec.moe_imbalance,
        )
        with pytest.raises(AssertionError):
            _assert_prefill_flops_independent_oracle()

    # Mutation 4: drop shared-prefix write term from compute_wave_cost
    orig_wave = eng.compute_wave_cost
    with monkeypatch.context() as m:
        m.setattr(
            eng,
            "compute_wave_cost",
            lambda k, l_sh, lp, bo, bt, **kw: orig_wave(k, l_sh, lp, bo, bt, **{**kw, "c_pre": 0.0}),
        )
        with pytest.raises(AssertionError):
            _assert_wave_cost_independent_oracle()
