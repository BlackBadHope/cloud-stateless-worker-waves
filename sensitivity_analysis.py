#!/usr/bin/env python3
"""
Sensitivity & Crossover Boundary Analysis Engine (CW4).

Identifies exact parameter thresholds where the paper's four headline claims
flip (client RAM ratio < 1.0, TPU E2E speedup < 1.0x prefill inversion,
DES spare-HBM OOM cliff & interactive P95 latency budgets, and Proposition 1
no-arbitrage pricing boundaries) using the real verifier formulas in
verify_engine_v3.py (Python 3.12+ stdlib only).
"""
from __future__ import annotations

import json
import math
import random
from typing import Any

from verify_engine_v3 import (
    GIB,
    SPECS,
    ModelHardwareSpec,
    cloud_client_ram_mib,
    decode_dual_roofline,
    evaluate_pricing_arbitrage,
    local_ro_shared_ram_mib,
    prefill_chunk_flops,
)


# ---------------------------------------------------------------------------
# 1. Client RAM Crossover Boundaries
# ---------------------------------------------------------------------------

def find_ram_crossover(
    m_fixed_mib: float,
    m_worker_mib: float,
    k_max: int = 500,
) -> dict[str, Any]:
    """Find smallest K in [1..k_max] where local RAM exceeds cloud control-plane RAM."""
    crossover_k: int | None = None
    for k in range(1, k_max + 1):
        local_mib = m_fixed_mib + k * m_worker_mib
        cloud_mib = cloud_client_ram_mib(k)
        if local_mib > cloud_mib:
            crossover_k = k
            break
    ratio_32 = (m_fixed_mib + 32.0 * m_worker_mib) / cloud_client_ram_mib(32)
    ratio_100 = (m_fixed_mib + 100.0 * m_worker_mib) / cloud_client_ram_mib(100)
    return {
        "m_fixed_mib": m_fixed_mib,
        "m_worker_mib": m_worker_mib,
        "k_max": k_max,
        "crossover_k": crossover_k,
        "ratio_at_k32": round(ratio_32, 4),
        "ratio_at_k100": round(ratio_100, 4),
    }


def analyze_client_ram_crossovers() -> dict[str, Any]:
    be_k32 = cloud_client_ram_mib(32) / 32.0
    be_k100 = cloud_client_ram_mib(100) / 100.0
    bare_20 = find_ram_crossover(m_fixed_mib=0.0, m_worker_mib=20.0, k_max=500)
    micro_1 = find_ram_crossover(m_fixed_mib=0.0, m_worker_mib=1.0, k_max=500)
    coro_025 = find_ram_crossover(m_fixed_mib=0.0, m_worker_mib=0.25, k_max=500)
    baseline_ro_always = all(
        local_ro_shared_ram_mib(k) > cloud_client_ram_mib(k) for k in range(1, 501)
    )
    return {
        "break_even_worker_mib_at_k32": round(be_k32, 4),
        "break_even_worker_mib_at_k100": round(be_k100, 4),
        "bare_python_20mib_crossover_k": bare_20["crossover_k"],
        "micro_1mib_worker_crossover": micro_1,
        "coroutine_025mib_crossover": coro_025,
        "baseline_ro_always_cloud_wins": baseline_ro_always,
    }


# ---------------------------------------------------------------------------
# 2. TPU End-to-End Speedup (<1.0x Prefill Inversion) Crossovers
# ---------------------------------------------------------------------------

def compute_e2e_point(
    spec: ModelHardwareSpec,
    steps: int,
    c0: int,
    delta: int,
    out_per_step: int,
    wave_l_shared: int,
    wave_l_priv: int,
    mfu: float,
) -> dict[str, Any]:
    """Compute exact Stateful vs Cloud-Wave Map+Reduce E2E TPU-slice-seconds."""
    eff_tflops = spec.total_peak_tflops * mfu * 1e12
    sf_pf100 = prefill_chunk_flops(spec, 0, c0)
    sf_pf85 = sf_pf100
    sf_dec_s = 0.0
    for t in range(1, steps + 1):
        lt = c0 + (t - 1) * delta
        if t >= 2:
            inc_f = prefill_chunk_flops(spec, lt - delta, delta)
            full_f = prefill_chunk_flops(spec, 0, lt)
            sf_pf100 += inc_f
            sf_pf85 += 0.85 * inc_f + 0.15 * full_f
        dr_sf = decode_dual_roofline(spec, 0, lt, mfu_override=mfu)
        if dr_sf["b_max"] <= 0 or dr_sf["agg_decode_tok_s"] <= 0:
            return {
                "status": "STATEFUL_OOM",
                "steps_k": steps,
                "wave_l_priv": wave_l_priv,
                "speedup_vs_sf_rho100_x": float("inf"),
                "speedup_vs_sf_rho85_x": float("inf"),
            }
        sf_dec_s += out_per_step / dr_sf["agg_decode_tok_s"]

    sf_100_e2e = sf_pf100 / eff_tflops + sf_dec_s
    sf_85_e2e = sf_pf85 / eff_tflops + sf_dec_s

    cw_full = decode_dual_roofline(spec, wave_l_shared, wave_l_priv, mfu_override=mfu)
    b_max = cw_full["b_max"]
    if b_max <= 0:
        return {
            "status": "WAVE_OOM",
            "steps_k": steps,
            "wave_l_priv": wave_l_priv,
            "speedup_vs_sf_rho100_x": 0.0,
            "speedup_vs_sf_rho85_x": 0.0,
        }
    n_full, rem = divmod(steps, b_max)
    cw_dec_s = 0.0
    if n_full > 0:
        cw_dec_s += 1.15 * (n_full * b_max * out_per_step) / cw_full["agg_decode_tok_s"]
    if rem > 0:
        cw_rem = decode_dual_roofline(spec, wave_l_shared, wave_l_priv, batch_override=rem, mfu_override=mfu)
        cw_dec_s += 1.15 * (rem * out_per_step) / cw_rem["agg_decode_tok_s"]

    cw_pf_flops = prefill_chunk_flops(spec, 0, wave_l_shared) + steps * prefill_chunk_flops(
        spec, wave_l_shared, wave_l_priv
    )
    reduce_in = 8_192 + steps * min(out_per_step, 350)
    reduce_pf_flops = prefill_chunk_flops(spec, 0, reduce_in)
    reduce_dr = decode_dual_roofline(spec, 0, reduce_in, batch_override=1, mfu_override=mfu)
    if reduce_dr["b_max"] <= 0:
        return {
            "status": "REDUCE_OOM",
            "steps_k": steps,
            "wave_l_priv": wave_l_priv,
            "speedup_vs_sf_rho100_x": 0.0,
            "speedup_vs_sf_rho85_x": 0.0,
        }
    reduce_dec_s = 1_500.0 / reduce_dr["agg_decode_tok_s"]
    cw_pf_s = (cw_pf_flops + reduce_pf_flops) / eff_tflops
    cw_e2e = cw_pf_s + cw_dec_s + reduce_dec_s
    return {
        "status": "OK",
        "steps_k": steps,
        "wave_l_priv": wave_l_priv,
        "sf_rho100_e2e_s": round(sf_100_e2e, 2),
        "sf_rho85_e2e_s": round(sf_85_e2e, 2),
        "cw_map_reduce_e2e_s": round(cw_e2e, 2),
        "speedup_vs_sf_rho100_x": round(sf_100_e2e / cw_e2e, 4),
        "speedup_vs_sf_rho85_x": round(sf_85_e2e / cw_e2e, 4),
    }


def find_horizon_crossover(
    spec: ModelHardwareSpec,
    c0: int,
    delta: int,
    out_per_step: int,
    wave_l_shared: int,
    wave_l_priv: int,
    mfu: float,
    k_min: int = 2,
    k_max: int = 120,
) -> dict[str, Any]:
    """Find smallest horizon K where E2E speedup >= 1.0x under rho=1.00 and rho=0.85."""
    k_cross_100: int | None = None
    k_cross_85: int | None = None
    prev_100: float | None = None
    at_100: float | None = None
    at_k32_100: float | None = None

    for k in range(k_min, k_max + 1):
        pt = compute_e2e_point(spec, k, c0, delta, out_per_step, wave_l_shared, wave_l_priv, mfu)
        s100 = pt["speedup_vs_sf_rho100_x"]
        s85 = pt["speedup_vs_sf_rho85_x"]
        if k == 32:
            at_k32_100 = s100
        if k_cross_85 is None and s85 >= 1.0:
            k_cross_85 = k
        if k_cross_100 is None and s100 >= 1.0:
            k_cross_100 = k
            at_100 = s100
            if k > k_min:
                prev_pt = compute_e2e_point(spec, k - 1, c0, delta, out_per_step, wave_l_shared, wave_l_priv, mfu)
                prev_100 = prev_pt["speedup_vs_sf_rho100_x"]
            break

    return {
        "spec": spec.name,
        "k_crossover_rho100": k_cross_100,
        "k_crossover_rho85": k_cross_85,
        "speedup_at_k_minus_1_rho100": prev_100,
        "speedup_at_k_rho100": at_100,
        "speedup_at_k32_rho100": at_k32_100,
    }


def find_priv_bloat_inversion(
    spec: ModelHardwareSpec,
    steps: int,
    c0: int,
    delta: int,
    out_per_step: int,
    wave_l_shared: int,
    mfu: float,
) -> dict[str, Any]:
    """Sweep wave_l_priv upward to find private-context bloat where speedup flips < 1.0x."""
    inv_priv: int | None = None
    inv_speedup: float | None = None
    inv_status: str | None = None
    for l_priv in range(4_096, 262_145, 4_096):
        pt = compute_e2e_point(spec, steps, c0, delta, out_per_step, wave_l_shared, l_priv, mfu)
        if pt["speedup_vs_sf_rho100_x"] < 1.0:
            inv_priv = l_priv
            inv_speedup = pt["speedup_vs_sf_rho100_x"]
            inv_status = pt["status"]
            break
    return {
        "spec": spec.name,
        "steps_k": steps,
        "wave_l_shared": wave_l_shared,
        "l_priv_inversion_rho100": inv_priv,
        "speedup_at_inversion_rho100": inv_speedup,
        "status_at_inversion": inv_status,
    }


def analyze_tpu_e2e_crossovers() -> dict[str, Any]:
    v5p = SPECS["v5p_dense70b_bf16"]
    moe = SPECS["v6e_moe128b_fp8"]
    return {
        "v5p_dense70b_median_horizon": find_horizon_crossover(
            v5p, 16_000, 1_550, 500, 32_768, 4_096, 0.50, k_min=2, k_max=90
        ),
        "v6e_moe128b_median_horizon": find_horizon_crossover(
            moe, 16_000, 1_550, 500, 32_768, 4_096, 0.35, k_min=2, k_max=60
        ),
        "v6e_moe128b_long91_priv_bloat": find_priv_bloat_inversion(
            moe, 91, 25_000, 3_560, 500, 65_536, 0.35
        ),
    }


# ---------------------------------------------------------------------------
# 3. DES Spare-HBM OOM Cliff & P95 Queueing Latency Budget Crossovers
# ---------------------------------------------------------------------------

def compute_b_eff(spec: ModelHardwareSpec, spare_frac: float, l_shared: int, l_priv: int) -> int:
    """Exact spare-HBM effective batch size per replica matching simulate_coupled_waves()."""
    shared_gib = (l_shared * spec.kv_bytes_per_tok) / GIB
    priv_gib = (l_priv * spec.kv_bytes_per_tok) / GIB
    spare_hbm = spec.kv_pool_gib * spare_frac - shared_gib
    if spare_hbm <= 0.0 or priv_gib <= 0.0:
        return 0
    return int(math.floor(spare_hbm / priv_gib))


def compute_spare_hbm_cliff(spec: ModelHardwareSpec, l_shared: int, l_priv: int) -> dict[str, Any]:
    """Exact analytical spare-HBM fraction below which b_eff drops to 0 (HBM_SPARE_OOM)."""
    shared_gib = (l_shared * spec.kv_bytes_per_tok) / GIB
    priv_gib = (l_priv * spec.kv_bytes_per_tok) / GIB
    min_frac = (shared_gib + priv_gib) / spec.kv_pool_gib
    return {
        "spec": spec.name,
        "kv_pool_gib": round(spec.kv_pool_gib, 3),
        "shared_gib": round(shared_gib, 3),
        "priv_gib": round(priv_gib, 3),
        "min_spare_frac_for_b1": round(min_frac, 4),
        "b_eff_at_15pct": compute_b_eff(spec, 0.15, l_shared, l_priv),
        "b_eff_at_35pct": compute_b_eff(spec, 0.35, l_shared, l_priv),
        "oom_at_15pct": compute_b_eff(spec, 0.15, l_shared, l_priv) == 0,
        "oom_at_35pct": compute_b_eff(spec, 0.35, l_shared, l_priv) == 0,
    }


def _des_single_point(
    spec: ModelHardwareSpec,
    m_replicas: int,
    spare_frac: float,
    l_shared: int,
    l_priv: int,
    bg_util: float,
    wave_k: int,
    *,
    warmup: int = 80,
    n_steady: int = 400,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Lightweight single-point M/G/c DES probe matching verify_engine_v3.simulate_coupled_waves()."""
    b_eff = compute_b_eff(spec, spare_frac, l_shared, l_priv)
    if b_eff <= 0:
        return {"status": "HBM_SPARE_OOM", "bg_util": bg_util, "wave_k": wave_k, "b_eff": 0, "p95_q98_s": None}

    rng = random.Random(seed)
    eff_tflops_per_rep = spec.total_peak_tflops * spec.eta_mfu * 1e12 * spare_frac
    shared_pf_s = prefill_chunk_flops(spec, 0, l_shared) / eff_tflops_per_rep
    shard_pf_s = prefill_chunk_flops(spec, l_shared, l_priv) / eff_tflops_per_rep
    evict_prob = 0.25 if spare_frac <= 0.20 else 0.05
    cobatch_drag = 0.65 if spare_frac <= 0.20 else 0.85

    r_used = min(m_replicas, max(1, math.ceil(wave_k / max(4, b_eff))))
    reduce_in = 8_192 + wave_k * 300
    reduce_pf_s = prefill_chunk_flops(spec, 0, reduce_in) / (spec.total_peak_tflops * spec.eta_mfu * 1e12)
    reduce_dr = decode_dual_roofline(spec, 0, reduce_in, batch_override=1)
    reduce_s = reduce_pf_s + (1_200.0 / max(15.0, reduce_dr["per_stream_tok_s"]))

    shards_per_rep = math.ceil(wave_k / r_used)
    dr_nom = decode_dual_roofline(spec, l_shared, l_priv, batch_override=min(shards_per_rep, b_eff))
    nom_svc = shared_pf_s + shards_per_rep * shard_pf_s + (shards_per_rep * 830.0 * 1.15) / (
        dr_nom["agg_decode_tok_s"] * spare_frac
    )
    mean_interarrival = (nom_svc * r_used) / max(0.05, m_replicas * bg_util)

    rep_free = [0.0] * m_replicas
    t_now = 0.0
    lat_q98: list[float] = []

    for arr_idx in range(warmup + n_steady):
        t_now += rng.expovariate(1.0 / mean_interarrival)
        idx_sorted = sorted(range(m_replicas), key=lambda idx: rep_free[idx])[:r_used]
        toks = [min(2048.0, max(200.0, rng.lognormvariate(math.log(750.0), 0.45))) for _ in range(wave_k)]
        shard_finishes: list[float] = []
        for pos, r_idx in enumerate(idx_sorted):
            my_toks = toks[pos::r_used]
            if not my_toks:
                continue
            t_start = max(t_now, rep_free[r_idx])
            dr_rep = decode_dual_roofline(spec, l_shared, l_priv, batch_override=min(len(my_toks), b_eff))
            eff_dec = dr_rep["agg_decode_tok_s"] * spare_frac
            eff_stream = max(8.0, dr_rep["per_stream_tok_s"] * cobatch_drag)
            evict_pen = (shared_pf_s + 0.5 * len(my_toks) * shard_pf_s) if rng.random() < evict_prob else 0.0
            t_pf_all = shared_pf_s + len(my_toks) * shard_pf_s + evict_pen
            t_dec_all = (sum(my_toks) * 1.15) / eff_dec
            my_sorted = sorted(my_toks)
            max_m = my_sorted[-1]
            rep_end = t_start + max(t_pf_all + t_dec_all, shared_pf_s + shard_pf_s + evict_pen + max_m / eff_stream)
            rep_free[r_idx] = rep_end
            for tk in my_sorted:
                frac = tk / max_m
                s_fin = (t_start - t_now) + max(
                    t_pf_all + t_dec_all * frac, shared_pf_s + shard_pf_s + evict_pen + tk / eff_stream
                )
                shard_finishes.append(s_fin)
        if arr_idx >= warmup:
            shard_finishes.sort()
            q98_idx = min(len(shard_finishes) - 1, max(0, math.ceil(0.98 * len(shard_finishes)) - 1))
            lat_q98.append(shard_finishes[q98_idx] + reduce_s)

    lat_q98.sort()
    p50 = lat_q98[int(0.50 * len(lat_q98))]
    p95 = lat_q98[int(0.95 * len(lat_q98))]
    return {
        "status": "OK",
        "bg_util": bg_util,
        "wave_k": wave_k,
        "b_eff": b_eff,
        "p50_q98_s": round(p50, 1),
        "p95_q98_s": round(p95, 1),
    }


def analyze_des_crossovers() -> dict[str, Any]:
    cliffs = {
        skey: compute_spare_hbm_cliff(SPECS[skey], 65_536, 8_192)
        for skey in ("v6e_dense70b_bf16", "v6e_dense70b_fp8", "v5p_dense70b_bf16", "v6e_moe128b_fp8")
    }
    moe = SPECS["v6e_moe128b_fp8"]
    util_pts = [
        _des_single_point(moe, 8, 0.15, 65_536, 8_192, u, 100)
        for u in (0.15, 0.30, 0.45, 0.65, 0.80)
    ]
    offpeak_k_pts = [
        _des_single_point(moe, 8, 0.35, 65_536, 8_192, 0.25, k)
        for k in (10, 32, 100, 250, 500)
    ]
    first_120_u = next((p["bg_util"] for p in util_pts if p["p95_q98_s"] > 120.0), None)
    first_300_u = next((p["bg_util"] for p in util_pts if p["p95_q98_s"] > 300.0), None)
    first_120_k_off = next((p["wave_k"] for p in offpeak_k_pts if p["p95_q98_s"] > 120.0), None)
    return {
        "spare_hbm_oom_cliffs": cliffs,
        "v6e_moe_peak15_k100_util_sweep": {
            "points": util_pts,
            "first_util_over_120s": first_120_u,
            "first_util_over_300s": first_300_u,
            "breaches_120s_budget": first_120_u is not None,
            "breaches_300s_budget": first_300_u is not None,
        },
        "v6e_moe_offpeak35_k_sweep": {
            "points": offpeak_k_pts,
            "first_k_over_120s": first_120_k_off,
        },
    }


# ---------------------------------------------------------------------------
# 4. Pricing No-Arbitrage Crossover Boundaries
# ---------------------------------------------------------------------------

def _bisect_arbitrage_threshold(eval_fn, lo: float = 0.50, hi: float = 1.00, iters: int = 28) -> float:
    """Find threshold x in [lo, hi] where min_dummy_reseller_vs_t1_direct_ratio crosses 1.0."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        res = eval_fn(mid)
        if res["min_dummy_reseller_vs_t1_direct_ratio"] < 1.0:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 5)


def analyze_pricing_crossovers() -> dict[str, Any]:
    c_priv_be = _bisect_arbitrage_threshold(lambda x: evaluate_pricing_arbitrage(c_priv=x, c_out=1.0))
    c_out_be = _bisect_arbitrage_threshold(lambda x: evaluate_pricing_arbitrage(c_priv=1.0, c_out=x))
    alpha_be = _bisect_arbitrage_threshold(lambda x: evaluate_pricing_arbitrage(c_priv=x, c_out=x))

    # c_sh upper crossover vs 0.10x Tier-1 Cached
    c_sh_10 = evaluate_pricing_arbitrage(c_sh=0.10)
    c_pre_sweep = []
    for cp in (1.00, 1.25, 1.50, 2.00):
        ev = evaluate_pricing_arbitrage(c_pre=cp)
        c_pre_sweep.append({
            "c_pre": cp,
            "legit_k32_discount_pct": ev["legit_k32_discount_pct"],
            "legit_k100_discount_pct": ev["legit_k100_discount_pct"],
            "min_dummy_reseller_vs_t1_direct_ratio": ev["min_dummy_reseller_vs_t1_direct_ratio"],
            "no_arbitrage_pass": ev["no_arbitrage_pass"],
        })

    return {
        "c_priv_break_even": c_priv_be,
        "c_out_break_even": c_out_be,
        "joint_alpha_break_even": alpha_be,
        "c_sh_zero_discount_vs_t1_cached": 0.10,
        "legit_k32_discount_at_c_sh_010_pct": c_sh_10["legit_k32_discount_pct"],
        "c_pre_sensitivity": c_pre_sweep,
    }


# ---------------------------------------------------------------------------
# Combined Sensitivity Report + Explicit Adversarial Boundary Cases
# ---------------------------------------------------------------------------

def compute_sensitivity_report() -> dict[str, Any]:
    ram = analyze_client_ram_crossovers()
    tpu = analyze_tpu_e2e_crossovers()
    des = analyze_des_crossovers()
    pr = analyze_pricing_crossovers()

    # >=4 Explicit adversarial boundary cases where headline advantages flip
    adv_ram_coro = find_ram_crossover(m_fixed_mib=0.0, m_worker_mib=0.25, k_max=500)
    adv_tpu_inv = compute_e2e_point(
        SPECS["v5p_dense70b_bf16"],
        steps=16,
        c0=16_000,
        delta=1_550,
        out_per_step=500,
        wave_l_shared=32_768,
        wave_l_priv=16_384,
        mfu=0.50,
    )
    moe_cliff = des["spare_hbm_oom_cliffs"]["v6e_moe128b_fp8"]["min_spare_frac_for_b1"]
    adv_des_oom_b = compute_b_eff(SPECS["v6e_moe128b_fp8"], moe_cliff - 0.005, 65_536, 8_192)
    adv_pr_2pct = evaluate_pricing_arbitrage(c_priv=0.98, c_out=0.98)

    adversarial_boundaries = [
        {
            "case": "client_ram_coroutine_inversion",
            "condition": "m_fixed=0 MiB, m_worker=0.25 MiB (in-process coroutines)",
            "flipped": (adv_ram_coro["crossover_k"] is None) and (adv_ram_coro["ratio_at_k100"] < 1.0),
            "metric": {"ratio_at_k100": adv_ram_coro["ratio_at_k100"], "crossover_k": adv_ram_coro["crossover_k"]},
        },
        {
            "case": "tpu_e2e_short_horizon_bloated_shard_inversion",
            "condition": "v5p Dense-70B BF16, steps=16, l_shared=32k, l_priv=16k",
            "flipped": (adv_tpu_inv["speedup_vs_sf_rho100_x"] < 1.0) and (adv_tpu_inv["speedup_vs_sf_rho85_x"] < 1.0),
            "metric": {
                "speedup_vs_sf_rho100_x": adv_tpu_inv["speedup_vs_sf_rho100_x"],
                "speedup_vs_sf_rho85_x": adv_tpu_inv["speedup_vs_sf_rho85_x"],
            },
        },
        {
            "case": "des_sparse_moe_spare_hbm_oom_cliff",
            "condition": f"v6e Sparse-MoE INT8 at spare_frac={round(moe_cliff - 0.005, 4)} (< {moe_cliff})",
            "flipped": adv_des_oom_b == 0,
            "metric": {"b_eff": adv_des_oom_b, "min_spare_frac_for_b1": moe_cliff},
        },
        {
            "case": "pricing_2pct_discount_breaks_no_arbitrage",
            "condition": "c_priv=0.98, c_out=0.98 (2% discount off Tier-1 Direct)",
            "flipped": (not adv_pr_2pct["no_arbitrage_pass"])
            and (adv_pr_2pct["min_dummy_reseller_vs_t1_direct_ratio"] < 1.0),
            "metric": {
                "min_dummy_reseller_vs_t1_direct_ratio": adv_pr_2pct["min_dummy_reseller_vs_t1_direct_ratio"],
                "no_arbitrage_pass": adv_pr_2pct["no_arbitrage_pass"],
            },
        },
    ]

    ok = all(item["flipped"] for item in adversarial_boundaries)
    return {
        "ok": ok,
        "client_ram_crossover": ram,
        "tpu_e2e_crossover": tpu,
        "des_hbm_and_queue_crossover": des,
        "pricing_arbitrage_crossover": pr,
        "adversarial_boundaries": adversarial_boundaries,
    }


def main() -> int:
    report = compute_sensitivity_report()
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
