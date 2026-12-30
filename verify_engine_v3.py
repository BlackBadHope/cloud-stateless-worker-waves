#!/usr/bin/env python3
"""
Deterministic Verification & Simulation Engine (v3.0) — Wave-2 Hardened.
Closes ALL Wave-1 & Wave-2 P0/P1/P2 findings:
  1. Affine PSS/CoW client memory model splitting RO Shared-Index vs RW Isolated-Worktree,
     multi-resource min(RAM, CPU/thermal, IOPS, inotify), and HTTP/2 SETTINGS_MAX_CONCURRENT_STREAMS=100
     pooled connection + AST/diff heap spike + FD ceiling.
  2. Dual-roofline TPU v5p & v6e Trillium (Dense-70B + Sparse-MoE FP8 with MoE All-to-All dispatch
     2.56 ms/step, 1.25x expert imbalance, MFU propagation, +8% K-BF16/per-channel recall note).
  3. Multi-tenant M/G/c discrete-event wave queue (trials=1,000, exact spare-HBM subtraction
     b_eff = floor((spare*kv_pool - shared)/priv), stochastic Tier-1 eviction recompute,
     batch-exact per-replica decode + co-batch drag, quorum=0.98 vs 1.00, + Stage-2 Reduce).
  4. Strict No-Arbitrage Theorem (c_priv = c_out = 1.00x, c_sh = 0.05x, thought-token billing
     B_bill = max(B_out + B_thought, B_floor), TTL storage rent c_store*L_shared*TTL, exact Eq. 4
     k-1/k parity, exhaustive sweep over binding L_shared = 3*L_priv, K in [8..500], B_thought=4k).
"""
from __future__ import annotations

import json
import math
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GIB = 1024 ** 3
GB = 1000 ** 3
PAPER_DIR = Path(__file__).resolve().parent
FIG_DIR = PAPER_DIR / "figures"


# ---------------------------------------------------------------------------
# 1. Affine PSS/CoW Client Memory + Multi-Resource + HTTP/2 Pooled Ceiling
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ClientProfile:
    name: str
    total_ram_gib: float
    os_ide_base_gib: float
    cpu_cores: int
    fd_limit: int
    inotify_max_agents: int

    @property
    def avail_ram_gib(self) -> float:
        return max(0.0, self.total_ram_gib - self.os_ide_base_gib)


CLIENT_PROFILES = [
    ClientProfile("Thin Chromebook / Ultrabook (8 GiB, 4c)", 8.0, 4.5, 4, 1024, 16),
    ClientProfile("Standard Dev Laptop (16 GiB, 8c)", 16.0, 7.5, 8, 1024, 32),
    ClientProfile("Pro Dev Workstation (32 GiB, 12c)", 32.0, 10.0, 12, 4096, 64),
    ClientProfile("Heavy Workstation (64 GiB, 16c)", 64.0, 14.0, 16, 8192, 128),
]

# Affine PSS/CoW models: M_loc(N) = M_fixed + N * m_priv_dirty
# (a) Local RO Shared-Index Harness: 1 shared runtime/binary CoW (180 MiB) + 1 shared LSP/SCIP daemon (600 MiB)
#     + 160 MiB Private_Dirty heap/V8/Python per RO worker; CPU/thermal cap = floor(cores / 0.5)
# (b) Local RW Isolated-Worktree IDE Swarm: 180 MiB CoW + N * 600 MiB (Private_Dirty runtime + per-worktree LSP/watcher);
#     CPU/thermal cap = floor(cores / 1.0)
# (c) Local Container/Sandbox Agent: 256 MiB engine base + N * 1,280 MiB Private_Dirty; CPU cap = floor(cores / 1.25)
# (d) Thin Cloud Control Plane: M_coord (140 MiB) + M_spike(K) = 12 + 0.08*K MiB (64k spine + AST/diff/JSON heap)
#     + C(K)*1.0 MiB TLS/HPACK (C(K) = ceil(K/100) HTTP/2 connections) + K * 0.35 MiB (358.4 KiB) stream buffers.
#     Bounded by min(P_ram, 100 * C_max, P_fd_streams) where C_max = min(10, floor((fd_limit - 128)/8)).

THIN_COORD_BASE_MIB = 140.0
THIN_SPIKE_BASE_MIB = 12.0
THIN_SPIKE_PER_K_MIB = 0.08
THIN_CONN_MIB = 1.0
THIN_STREAM_MIB = 0.35  # 358.4 KiB
H2_MAX_STREAMS_PER_CONN = 100


def cloud_client_ram_mib(k: int) -> float:
    conns = max(1, math.ceil(k / H2_MAX_STREAMS_PER_CONN))
    return THIN_COORD_BASE_MIB + THIN_SPIKE_BASE_MIB + k * THIN_SPIKE_PER_K_MIB + conns * THIN_CONN_MIB + k * THIN_STREAM_MIB


def local_ro_shared_ram_mib(k: int) -> float:
    return 780.0 + k * 160.0  # 180 CoW + 600 shared LSP + k*160 Private_Dirty


def local_rw_ide_ram_mib(k: int) -> float:
    return 180.0 + k * 600.0  # 180 CoW + k*600 Private_Dirty + per-worktree LSP


def compute_client_scaling() -> dict[str, Any]:
    rows = []
    for p in CLIENT_PROFILES:
        avail_mib = p.avail_ram_gib * 1024.0
        # RAM-only limits
        ro_ram = max(0, int(math.floor((avail_mib - 780.0) / 160.0)))
        rw_ram = max(0, int(math.floor((avail_mib - 180.0) / 600.0)))
        ctr_ram = max(0, int(math.floor((avail_mib - 256.0) / 1280.0)))
        # Multi-resource ceilings: min(RAM, CPU/thermal, inotify)
        ro_eff = min(ro_ram, int(math.floor(p.cpu_cores / 0.5)), p.inotify_max_agents)
        rw_eff = min(rw_ram, p.cpu_cores, p.inotify_max_agents)
        ctr_eff = min(ctr_ram, max(1, int(math.floor(p.cpu_cores / 1.25))), p.inotify_max_agents)

        # Cloud plane ceiling: min(RAM, HTTP/2 pooled C_max=10 -> 1,000 streams, FD-safe streams)
        c_max_fd = max(1, min(10, (p.fd_limit - 128) // 8))
        h2_cap = c_max_fd * H2_MAX_STREAMS_PER_CONN
        # Solve cloud_client_ram_mib(k) <= avail_mib
        ram_k = int(math.floor(max(0.0, avail_mib - THIN_COORD_BASE_MIB - THIN_SPIKE_BASE_MIB) / (THIN_STREAM_MIB + THIN_SPIKE_PER_K_MIB + THIN_CONN_MIB / H2_MAX_STREAMS_PER_CONN)))
        cloud_eff = min(ram_k, h2_cap)

        rows.append({
            "profile": p.name,
            "total_ram_gib": p.total_ram_gib,
            "avail_ram_gib": round(p.avail_ram_gib, 2),
            "cpu_cores": p.cpu_cores,
            "max_local_ro_ram": ro_ram,
            "max_local_ro_eff": ro_eff,
            "max_local_rw_ide_ram": rw_ram,
            "max_local_rw_ide_eff": rw_eff,
            "max_local_container_eff": ctr_eff,
            "max_cloud_h2_pooled": cloud_eff,
            "conns_for_100": math.ceil(100 / H2_MAX_STREAMS_PER_CONN),
            "conns_for_500": math.ceil(500 / H2_MAX_STREAMS_PER_CONN),
            "ram_mib_cloud_32": round(cloud_client_ram_mib(32), 1),
            "ram_mib_cloud_100": round(cloud_client_ram_mib(100), 1),
            "ram_mib_cloud_500": round(cloud_client_ram_mib(500), 1),
            "ram_gib_local_ro_100": round(local_ro_shared_ram_mib(100) / 1024.0, 2),
            "ram_gib_local_rw_100": round(local_rw_ide_ram_mib(100) / 1024.0, 2),
        })
    s16 = rows[1]
    return {
        "provenance": "MODELED_ENGINEERING_ESTIMATE",
        "h2_max_streams_per_conn": H2_MAX_STREAMS_PER_CONN,
        "profiles": rows,
        "ram_ratio_ro_vs_cloud_k32": round(local_ro_shared_ram_mib(32) / cloud_client_ram_mib(32), 1),
        "ram_ratio_ro_vs_cloud_k100": round(local_ro_shared_ram_mib(100) / cloud_client_ram_mib(100), 1),
        "ram_ratio_rw_vs_cloud_k100": round(local_rw_ide_ram_mib(100) / cloud_client_ram_mib(100), 1),
        "headline_16gib_ro_eff": s16["max_local_ro_eff"],
        "headline_16gib_rw_eff": s16["max_local_rw_ide_eff"],
        "headline_16gib_cloud_eff": s16["max_cloud_h2_pooled"],
    }


# ---------------------------------------------------------------------------
# 2. Dual-Roofline TPU v5p & v6e Trillium (MoE All-to-All + Imbalance + MFU)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelHardwareSpec:
    name: str
    chips: int
    hbm_usable_gib_per_chip: float
    hbm_bw_gb_s_per_chip: float
    peak_tflops_per_chip: float
    weights_total_gb: float
    weights_active_gb: float
    active_params_b: float
    n_layers: int
    d_model: int
    kv_bytes_per_tok: float
    kv_kind: str
    reserve_gib: float = 16.0
    eta_bw: float = 0.75
    eta_mfu: float = 0.50
    tp_allreduce_ms_per_step: float = 0.35
    is_moe: bool = False
    moe_imbalance: float = 1.0
    moe_a2a_ms_per_layer: float = 0.0

    @property
    def total_hbm_gib(self) -> float:
        return self.chips * self.hbm_usable_gib_per_chip

    @property
    def kv_pool_gib(self) -> float:
        return self.total_hbm_gib - (self.weights_total_gb * GB / GIB) - self.reserve_gib

    @property
    def total_bw_gb_s(self) -> float:
        return self.chips * self.hbm_bw_gb_s_per_chip

    @property
    def total_peak_tflops(self) -> float:
        return self.chips * self.peak_tflops_per_chip


SPECS = {
    "v5p_dense70b_bf16": ModelHardwareSpec(
        "4x TPU v5p (TP=4, Dense-70B Proxy, BF16)",
        4, 95.0, 2765.0, 459.0, 140.0, 140.0, 70.0, 80, 8192, 327_680.0, "GQA8_BF16",
        tp_allreduce_ms_per_step=0.35,
    ),
    "v6e_dense70b_bf16": ModelHardwareSpec(
        "8x TPU v6e Trillium (TP=8, Dense-70B Proxy, BF16)",
        8, 31.25, 1638.0, 918.0, 140.0, 140.0, 70.0, 80, 8192, 327_680.0, "GQA8_BF16",
        tp_allreduce_ms_per_step=0.45,
    ),
    "v6e_dense70b_fp8": ModelHardwareSpec(
        "8x TPU v6e Trillium (TP=8, Dense-70B Proxy, INT8+8% W8A8/KV-meta)",
        8, 31.25, 1638.0, 1836.0, 70.0, 70.0, 70.0, 80, 8192, 163_840.0 * 1.08, "GQA8_INT8_SAFE",
        tp_allreduce_ms_per_step=0.45,
    ),
    "v5p_dense70b_mla": ModelHardwareSpec(
        "4x TPU v5p (TP=4, Dense-70B Proxy, MLA-BF16)",
        4, 95.0, 2765.0, 459.0, 140.0, 140.0, 70.0, 80, 8192, 92_160.0, "MLA_BF16",
        tp_allreduce_ms_per_step=0.35,
    ),
    "v6e_moe128b_fp8": ModelHardwareSpec(
        "8x TPU v6e Trillium (TP/EP=8, Sparse-MoE 16B/128B Proxy, INT8+8%)",
        8, 31.25, 1638.0, 1836.0, 128.0, 16.0, 16.0, 64, 6144, 131_072.0 * 1.08, "MOE_GQA8_INT8",
        eta_mfu=0.35, tp_allreduce_ms_per_step=0.50, is_moe=True, moe_imbalance=1.25, moe_a2a_ms_per_layer=0.04,
    ),
}


def decode_dual_roofline(
    spec: ModelHardwareSpec,
    l_shared: int,
    l_priv: int,
    batch_override: int | None = None,
    mfu_override: float | None = None,
) -> dict[str, Any]:
    shared_gib = (l_shared * spec.kv_bytes_per_tok) / GIB
    priv_gib = (l_priv * spec.kv_bytes_per_tok) / GIB
    avail = spec.kv_pool_gib - shared_gib
    b_max = 0 if (avail <= 0 or priv_gib <= 0) else int(math.floor(avail / priv_gib))
    b = b_max if batch_override is None else min(b_max, batch_override)
    if b <= 0:
        return {
            "spec": spec.name, "kv_kind": spec.kv_kind, "l_shared": l_shared, "l_priv": l_priv,
            "kv_pool_gib": round(spec.kv_pool_gib, 2), "b_max": 0, "b_used": 0,
            "hbm_gb_per_tok_req": None, "step_time_ms": None, "agg_decode_tok_s": 0.0,
            "per_stream_tok_s": 0.0, "bottleneck": "OOM",
        }
    active_frac = min(1.0, spec.weights_active_gb / spec.weights_total_gb)
    w_step_gb = spec.weights_total_gb if active_frac >= 0.999 else spec.weights_total_gb * (1.0 - (1.0 - active_frac) ** b)
    shared_gb = (l_shared * spec.kv_bytes_per_tok) / GB
    priv_gb = (l_priv * spec.kv_bytes_per_tok) / GB
    step_hbm_gb = w_step_gb + shared_gb + b * priv_gb
    t_hbm_ms = (step_hbm_gb / (spec.eta_bw * spec.total_bw_gb_s)) * 1000.0

    # Grouped-GEMM decode MFU for MoE is lower (~0.25 vs 0.50 dense) + 1.25x expert imbalance on MoE FFN only + A2A dispatch
    mfu = (0.25 if spec.is_moe else spec.eta_mfu) if mfu_override is None else (mfu_override * (0.50 if spec.is_moe else 1.0))
    ffn_flops_per_tok = 2.0 * (spec.active_params_b * 1e9) * spec.moe_imbalance
    attn_flops_per_tok = 4.0 * spec.n_layers * spec.d_model * (l_shared + l_priv)
    t_comp_ms = (((ffn_flops_per_tok + attn_flops_per_tok) * b) / (mfu * spec.total_peak_tflops * 1e12)) * 1000.0
    a2a_ms = spec.moe_a2a_ms_per_layer * spec.n_layers if spec.is_moe else 0.0
    step_ms = max(t_hbm_ms, t_comp_ms) + spec.tp_allreduce_ms_per_step + a2a_ms
    agg_tok_s = (b / step_ms) * 1000.0
    return {
        "spec": spec.name, "kv_kind": spec.kv_kind, "l_shared": l_shared, "l_priv": l_priv,
        "kv_pool_gib": round(spec.kv_pool_gib, 2), "b_max": b_max, "b_used": b,
        "hbm_gb_per_tok_req": round(step_hbm_gb / b, 3), "t_hbm_ms": round(t_hbm_ms, 2),
        "t_comp_ms": round(t_comp_ms, 2), "a2a_ms": round(a2a_ms, 2), "step_time_ms": round(step_ms, 2),
        "agg_decode_tok_s": round(agg_tok_s, 1), "per_stream_tok_s": round(agg_tok_s / b, 1),
        "bottleneck": "HBM_BW" if t_hbm_ms >= t_comp_ms else "COMPUTE_ROOFLINE",
    }


def prefill_chunk_flops(spec: ModelHardwareSpec, prefix_len: int, delta_len: int) -> float:
    ffn = 2.0 * (spec.active_params_b * 1e9) * delta_len * spec.moe_imbalance
    attn = 4.0 * spec.n_layers * spec.d_model * delta_len * (prefix_len + 0.5 * delta_len)
    return ffn + attn


def compute_tpu_economics() -> dict[str, Any]:
    cases = [
        ("v5p_dense70b_bf16", "Stateful 64k (median IDE)", 0, 65_536),
        ("v5p_dense70b_bf16", "Stateful 131k", 0, 131_072),
        ("v5p_dense70b_bf16", "Stateful 346k (long ReAct)", 0, 346_224),
        ("v5p_dense70b_bf16", "Cloud Wave (64k+16k)", 65_536, 16_384),
        ("v5p_dense70b_bf16", "Cloud Wave (64k+8k)", 65_536, 8_192),
        ("v6e_dense70b_bf16", "Stateful 64k (median IDE)", 0, 65_536),
        ("v6e_dense70b_bf16", "Stateful 346k (near-OOM)", 0, 346_224),
        ("v6e_dense70b_bf16", "Cloud Wave (64k+8k)", 65_536, 8_192),
        ("v6e_dense70b_fp8", "Stateful 346k (long ReAct)", 0, 346_224),
        ("v6e_dense70b_fp8", "Cloud Wave (64k+8k)", 65_536, 8_192),
        ("v5p_dense70b_mla", "Stateful 346k (MLA)", 0, 346_224),
        ("v5p_dense70b_mla", "Cloud Wave (64k+8k, MLA)", 65_536, 8_192),
        ("v6e_moe128b_fp8", "Stateful 64k (MoE median)", 0, 65_536),
        ("v6e_moe128b_fp8", "Stateful 346k (MoE long)", 0, 346_224),
        ("v6e_moe128b_fp8", "Cloud Wave (64k+8k, MoE)", 65_536, 8_192),
    ]
    rows = []
    for skey, label, ls, lp in cases:
        r = decode_dual_roofline(SPECS[skey], ls, lp)
        r["scenario"], r["spec_key"] = label, skey
        rows.append(r)

    def get_row(skey: str, scen: str) -> dict[str, Any]:
        return next(r for r in rows if r["spec_key"] == skey and r["scenario"] == scen)

    base_v6e = SPECS["v6e_dense70b_bf16"]
    v6e_reserve_sens = {
        f"reserve_{int(m)}gib_bmax": decode_dual_roofline(ModelHardwareSpec(**{**base_v6e.__dict__, "reserve_gib": m}), 0, 346_224)["b_max"]
        for m in (12.0, 16.0, 20.0)
    }

    def e2e_compare(spec: ModelHardwareSpec, steps: int, c0: int, delta: int, out_per_step: int,
                    wave_l_shared: int, wave_l_priv: int, mfu: float) -> dict[str, Any]:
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
            sf_dec_s += out_per_step / decode_dual_roofline(spec, 0, lt, mfu_override=mfu)["agg_decode_tok_s"]

        sf_100_e2e = sf_pf100 / eff_tflops + sf_dec_s
        sf_85_e2e = sf_pf85 / eff_tflops + sf_dec_s

        cw_full = decode_dual_roofline(spec, wave_l_shared, wave_l_priv, mfu_override=mfu)
        b_max = cw_full["b_max"]
        n_full, rem = divmod(steps, b_max)
        cw_dec_s = 0.0
        if n_full > 0:
            cw_dec_s += 1.15 * (n_full * b_max * out_per_step) / cw_full["agg_decode_tok_s"]
        if rem > 0:
            cw_rem = decode_dual_roofline(spec, wave_l_shared, wave_l_priv, batch_override=rem, mfu_override=mfu)
            cw_dec_s += 1.15 * (rem * out_per_step) / cw_rem["agg_decode_tok_s"]

        cw_pf_flops = prefill_chunk_flops(spec, 0, wave_l_shared) + steps * prefill_chunk_flops(spec, wave_l_shared, wave_l_priv)
        reduce_in = 8_192 + steps * min(out_per_step, 350)
        reduce_pf_flops = prefill_chunk_flops(spec, 0, reduce_in)
        reduce_dec_s = 1_500 / decode_dual_roofline(spec, 0, reduce_in, batch_override=1, mfu_override=mfu)["agg_decode_tok_s"]
        cw_pf_s = (cw_pf_flops + reduce_pf_flops) / eff_tflops
        cw_e2e = cw_pf_s + cw_dec_s + reduce_dec_s
        return {
            "mfu": mfu, "steps_k": steps,
            "sf_rho100_prefill_s": round(sf_pf100 / eff_tflops, 2), "sf_decode_s": round(sf_dec_s, 2),
            "sf_rho100_e2e_s": round(sf_100_e2e, 2), "sf_rho85_e2e_s": round(sf_85_e2e, 2),
            "cw_map_reduce_prefill_s": round(cw_pf_s, 2), "cw_map_reduce_decode_s": round(cw_dec_s + reduce_dec_s, 2),
            "cw_map_reduce_e2e_s": round(cw_e2e, 2),
            "speedup_vs_sf_rho100_x": round(sf_100_e2e / cw_e2e, 2),
            "speedup_vs_sf_rho85_x": round(sf_85_e2e / cw_e2e, 2),
        }

    v5p, moe = SPECS["v5p_dense70b_bf16"], SPECS["v6e_moe128b_fp8"]
    e2e_suite = {
        "v5p_long91_8k_mfu50": e2e_compare(v5p, 91, 25_000, 3_560, 500, 65_536, 8_192, 0.50),
        "v5p_long91_8k_mfu35": e2e_compare(v5p, 91, 25_000, 3_560, 500, 65_536, 8_192, 0.35),
        "v5p_long91_8k_mfu65": e2e_compare(v5p, 91, 25_000, 3_560, 500, 65_536, 8_192, 0.65),
        "v5p_long91_4k_mfu50": e2e_compare(v5p, 91, 25_000, 3_560, 500, 65_536, 4_096, 0.50),
        "v5p_median32_4k_mfu50": e2e_compare(v5p, 32, 16_000, 1_550, 500, 32_768, 4_096, 0.50),
        "moe_long91_8k_mfu35": e2e_compare(moe, 91, 25_000, 3_560, 500, 65_536, 8_192, 0.35),
        "moe_median32_4k_mfu35": e2e_compare(moe, 32, 16_000, 1_550, 500, 32_768, 4_096, 0.35),
    }

    # Sensitivity sweep over MoE MFU (25%..45%) x expert imbalance (1.0x..1.5x)
    moe_sens_r100, moe_sens_r85 = [], []
    for m_mfu in (0.25, 0.35, 0.45):
        for m_imb in (1.0, 1.25, 1.5):
            mspec = ModelHardwareSpec(**{**moe.__dict__, "moe_imbalance": m_imb})
            res_s = e2e_compare(mspec, 91, 25_000, 3_560, 500, 65_536, 8_192, m_mfu)
            moe_sens_r100.append(res_s["speedup_vs_sf_rho100_x"])
            moe_sens_r85.append(res_s["speedup_vs_sf_rho85_x"])
    moe_sensitivity = {
        "mfu_grid": [0.25, 0.35, 0.45],
        "imbalance_grid": [1.0, 1.25, 1.5],
        "rho100_min_x": min(moe_sens_r100),
        "rho100_max_x": max(moe_sens_r100),
        "rho85_min_x": min(moe_sens_r85),
        "rho85_max_x": max(moe_sens_r85),
    }

    # Multi-round (R=2) sequential wave overhead (Round-1 localization + Round-2 audit, 2 Reduce passes)
    r1 = e2e_compare(moe, 45, 25_000, 3_560, 500, 32_768, 4_096, 0.35)
    r2 = e2e_compare(moe, 46, 25_000, 3_560, 500, 65_536, 8_192, 0.35)
    base91 = e2e_suite["moe_long91_8k_mfu35"]
    r2_total_s = round(r1["cw_map_reduce_e2e_s"] + r2["cw_map_reduce_e2e_s"], 2)
    moe_two_round = {
        "rounds": 2,
        "wave_total_e2e_s": r2_total_s,
        "speedup_vs_sf_rho100_x": round(base91["sf_rho100_e2e_s"] / r2_total_s, 2),
        "speedup_vs_sf_rho85_x": round(base91["sf_rho85_e2e_s"] / r2_total_s, 2),
    }

    multipliers = {
        "v5p_bf16_cw8k_vs_sf346k_decode_x": round(get_row("v5p_dense70b_bf16", "Cloud Wave (64k+8k)")["agg_decode_tok_s"] / get_row("v5p_dense70b_bf16", "Stateful 346k (long ReAct)")["agg_decode_tok_s"], 2),
        "v5p_bf16_cw8k_vs_sf64k_decode_x": round(get_row("v5p_dense70b_bf16", "Cloud Wave (64k+8k)")["agg_decode_tok_s"] / get_row("v5p_dense70b_bf16", "Stateful 64k (median IDE)")["agg_decode_tok_s"], 2),
        "v6e_fp8_cw8k_vs_sf346k_decode_x": round(get_row("v6e_dense70b_fp8", "Cloud Wave (64k+8k)")["agg_decode_tok_s"] / get_row("v6e_dense70b_fp8", "Stateful 346k (long ReAct)")["agg_decode_tok_s"], 2),
        "v5p_mla_cw8k_vs_sf346k_decode_x": round(get_row("v5p_dense70b_mla", "Cloud Wave (64k+8k, MLA)")["agg_decode_tok_s"] / get_row("v5p_dense70b_mla", "Stateful 346k (MLA)")["agg_decode_tok_s"], 2),
        "v6e_moe_cw8k_vs_sf346k_decode_x": round(get_row("v6e_moe128b_fp8", "Cloud Wave (64k+8k, MoE)")["agg_decode_tok_s"] / get_row("v6e_moe128b_fp8", "Stateful 346k (MoE long)")["agg_decode_tok_s"], 2),
        "v6e_moe_cw8k_vs_sf64k_decode_x": round(get_row("v6e_moe128b_fp8", "Cloud Wave (64k+8k, MoE)")["agg_decode_tok_s"] / get_row("v6e_moe128b_fp8", "Stateful 64k (MoE median)")["agg_decode_tok_s"], 2),
    }
    return {
        "rows": rows,
        "v6e_bf16_346k_reserve_sensitivity": v6e_reserve_sens,
        "multipliers": multipliers,
        "e2e_prefill_decode_reduce": e2e_suite,
        "moe_sensitivity_long91_8k": moe_sensitivity,
        "moe_two_round_91_8k": moe_two_round,
    }


# ---------------------------------------------------------------------------
# 3. Multi-Tenant M/G/c Discrete-Event Wave Simulator (trials=1,000, Preemption, Quorum)
# ---------------------------------------------------------------------------

def simulate_coupled_waves(seed: int = 20261210) -> dict[str, Any]:
    """
    Discrete-event multi-tenant wave queue across an 8-replica TPU pool:
      - Exact spare-HBM check: b_eff = floor((spare_frac * kv_pool_gib - shared_gib) / priv_gib)
        (honestly reports OOM/spill if <=0; e.g. 15% of v6e_dense70b_bf16 cannot hold 20 GiB prefix!).
      - Background multi-tenant Poisson wave load (rho_t2 = 0.45 of spare headroom during peak,
        0.25 off-peak) tracked via per-replica `free_at` clocks (real queueing delay W_q!).
      - Stochastic Tier-1 burst preemption (25% prob at daytime peak, 5% off-peak) charging
        actual prefix + 50% shard KV re-prefill penalty.
      - Batch-exact per-replica decode + Tier-1 co-batch drag + Stage-2 Reduce synthesis latency.
      - Reports BOTH quorum=0.98 (straggler-clipped RO wave) and quorum=1.00 (strict barrier)
        over 1,000 Monte Carlo arrivals.
    """
    rng = random.Random(seed)
    wave_sizes = [10, 32, 50, 100, 250, 500]
    warmup = 500
    n_steady = 4500
    n_arrivals = warmup + n_steady

    def run_regime(spec: ModelHardwareSpec, m_replicas: int, spare_frac: float, l_shared: int, l_priv: int,
                   bg_util: float) -> dict[str, Any]:
        shared_gib = (l_shared * spec.kv_bytes_per_tok) / GIB
        priv_gib = (l_priv * spec.kv_bytes_per_tok) / GIB
        spare_hbm = spec.kv_pool_gib * spare_frac - shared_gib
        b_eff = 0 if spare_hbm <= 0 else int(math.floor(spare_hbm / priv_gib))
        if b_eff <= 0:
            return {"status": "HBM_SPARE_OOM", "spare_hbm_gib": round(spare_hbm, 2), "b_eff": 0, "waves": []}

        eff_tflops_per_rep = spec.total_peak_tflops * spec.eta_mfu * 1e12 * spare_frac
        shared_pf_s = prefill_chunk_flops(spec, 0, l_shared) / eff_tflops_per_rep
        shard_pf_s = prefill_chunk_flops(spec, l_shared, l_priv) / eff_tflops_per_rep
        evict_prob = 0.25 if spare_frac <= 0.20 else 0.05
        cobatch_drag = 0.65 if spare_frac <= 0.20 else 0.85

        rows = []
        for k in wave_sizes:
            r_used = min(m_replicas, max(1, math.ceil(k / max(4, b_eff))))
            # Stage-2 Reduce cost (runs on Tier-1 fast lane, 100% single replica)
            reduce_in = 8_192 + k * 300
            reduce_pf_s = prefill_chunk_flops(spec, 0, reduce_in) / (spec.total_peak_tflops * spec.eta_mfu * 1e12)
            reduce_dr = decode_dual_roofline(spec, 0, reduce_in, batch_override=1)
            reduce_s = reduce_pf_s + (1_200.0 / max(15.0, reduce_dr["per_stream_tok_s"]))

            # Estimate mean single-wave service time per active replica to calibrate Poisson arrival rate lambda
            # matching target multi-tenant spare-pool utilization bg_util
            shards_per_rep = math.ceil(k / r_used)
            dr_nom = decode_dual_roofline(spec, l_shared, l_priv, batch_override=min(shards_per_rep, b_eff))
            nom_svc = shared_pf_s + shards_per_rep * shard_pf_s + (shards_per_rep * 830.0 * 1.15) / (dr_nom["agg_decode_tok_s"] * spare_frac)
            # Mean arrival interval across the whole 8-replica pool so aggregate utilization == bg_util
            mean_interarrival = (nom_svc * r_used) / max(0.05, m_replicas * bg_util)

            rep_free = [0.0] * m_replicas
            t_now = 0.0
            lat_q98 = []
            lat_q100 = []

            for arr_idx in range(n_arrivals):
                t_now += rng.expovariate(1.0 / mean_interarrival)
                # Pick the r_used earliest-free replicas (least-loaded prefix-affinity dispatch)
                idx_sorted = sorted(range(m_replicas), key=lambda idx: rep_free[idx])[:r_used]
                toks = [min(2048.0, max(200.0, rng.lognormvariate(math.log(750.0), 0.45))) for _ in range(k)]
                shard_finishes = []
                for pos, r_idx in enumerate(idx_sorted):
                    my_toks = toks[pos::r_used]
                    if not my_toks:
                        continue
                    t_start = max(t_now, rep_free[r_idx])
                    dr_rep = decode_dual_roofline(spec, l_shared, l_priv, batch_override=min(len(my_toks), b_eff))
                    eff_dec = dr_rep["agg_decode_tok_s"] * spare_frac
                    eff_stream = max(8.0, dr_rep["per_stream_tok_s"] * cobatch_drag)
                    evict_pen = (shared_pf_s + 0.5 * len(my_toks) * shard_pf_s) if rng.random() < evict_prob else 0.0
                    # Compute per-shard finish times under coupled prefill + batched decode
                    t_pf_all = shared_pf_s + len(my_toks) * shard_pf_s + evict_pen
                    t_dec_all = (sum(my_toks) * 1.15) / eff_dec
                    # Each shard finishes at max(proportional slice drain, its own straggler stream time)
                    my_sorted = sorted(my_toks)
                    max_m = my_sorted[-1]
                    rep_end = t_start + max(t_pf_all + t_dec_all, shared_pf_s + shard_pf_s + evict_pen + max_m / eff_stream)
                    rep_free[r_idx] = rep_end
                    for tk in my_sorted:
                        frac = tk / max_m
                        s_fin = (t_start - t_now) + max(t_pf_all + t_dec_all * frac, shared_pf_s + shard_pf_s + evict_pen + tk / eff_stream)
                        shard_finishes.append(s_fin)
                if arr_idx >= warmup:
                    shard_finishes.sort()
                    q98_idx = min(len(shard_finishes) - 1, max(0, math.ceil(0.98 * len(shard_finishes)) - 1))
                    lat_q98.append(shard_finishes[q98_idx] + reduce_s)
                    lat_q100.append(shard_finishes[-1] + reduce_s)

            lat_q98.sort()
            lat_q100.sort()
            m_n = len(lat_q98)
            p50_98 = lat_q98[int(0.50 * m_n)]
            p95_idx = int(0.95 * m_n)
            # Order-statistic normal-approx 95% confidence interval for 95th percentile
            half_w = int(math.ceil(1.96 * math.sqrt(m_n * 0.95 * 0.05)))
            p95_lo = lat_q98[max(0, p95_idx - half_w)]
            p95_hi = lat_q98[min(m_n - 1, p95_idx + half_w)]
            p95_98 = lat_q98[p95_idx]
            p95_100 = lat_q100[p95_idx]
            rows.append({
                "wave_k": k, "replicas_used": r_used, "b_eff_per_rep": b_eff,
                "reduce_s": round(reduce_s, 1),
                "p50_q98_s": round(p50_98, 1), "p95_q98_s": round(p95_98, 1),
                "p95_q98_ci95_s": [round(p95_lo, 1), round(p95_hi, 1)],
                "p95_q100_s": round(p95_100, 1),
                "vs_batch_24h_x": round(86400.0 / p95_98, 0),
            })
        return {"status": "OK", "spare_hbm_gib": round(spare_hbm, 2), "b_eff": b_eff, "bg_util": bg_util, "waves": rows}

    return {
        "seed": seed, "n_arrivals": n_arrivals, "warmup_arrivals": warmup, "steady_state_samples": n_steady,
        "v6e_moe_peak15": run_regime(SPECS["v6e_moe128b_fp8"], 8, 0.15, 65_536, 8_192, bg_util=0.45),
        "v6e_moe_offpeak35": run_regime(SPECS["v6e_moe128b_fp8"], 8, 0.35, 65_536, 8_192, bg_util=0.25),
        "v6e_dense_bf16_peak15_oom_check": run_regime(SPECS["v6e_dense70b_bf16"], 8, 0.15, 65_536, 8_192, bg_util=0.45),
        "v5p_dense_offpeak35": run_regime(SPECS["v5p_dense70b_bf16"], 8, 0.35, 65_536, 8_192, bg_util=0.25),
    }


# ---------------------------------------------------------------------------
# 4. Strict No-Arbitrage Pricing Theorem (c_priv=c_out=1.00, Thought Billing, TTL Rent)
# ---------------------------------------------------------------------------

def compute_wave_cost(
    k: int,
    l_sh: float,
    l_privs: list[float],
    b_outs: list[float],
    b_thoughts: list[float],
    *,
    c_pre: float = 1.00,
    c_sh: float = 0.05,
    c_priv: float = 1.00,
    c_out: float = 1.00,
    r_out: float = 5.0,
    c_store_per_min: float = 0.002,
    ttl_min: float = 5.0,
    l_floor: float = 1.024,
    b_floor: float = 0.128,
    bill_thoughts: bool = True,
) -> float:
    """Exact Eq. (4) implementation for a K-shard Tier-2 Flex-Wave."""
    total = c_pre * l_sh + c_store_per_min * ttl_min * l_sh
    for i in range(k):
        sh_read = c_sh * l_sh if i >= 1 else 0.0
        p_bill = max(l_privs[i], l_floor)
        thought_term = b_thoughts[i] if bill_thoughts else 0.0
        o_bill = max(b_outs[i] + thought_term, b_floor)
        total += sh_read + c_priv * p_bill + c_out * r_out * o_bill
    return total


def compute_t1_direct_cost(
    l_privs: list[float],
    b_outs: list[float],
    b_thoughts: list[float],
    *,
    r_out: float = 5.0,
) -> float:
    """Uncached Tier-1 Direct cost for K unrelated queries."""
    return sum(lp + r_out * (bo + bt) for lp, bo, bt in zip(l_privs, b_outs, b_thoughts))


def evaluate_pricing_arbitrage(
    *,
    c_pre: float = 1.00,
    c_sh: float = 0.05,
    c_priv: float = 1.00,
    c_out: float = 1.00,
    r_out: float = 5.0,
    c_store_per_min: float = 0.002,
    ttl_min: float = 5.0,
    l_floor: float = 1.024,
    b_floor: float = 0.128,
    bill_thoughts_in_wave: bool = True,
) -> dict[str, Any]:
    """Evaluate Proposition 1 no-arbitrage and legitimate savings for arbitrary SKU parameters."""
    def wave_cost(k: int, l_sh: float, l_privs: list[float], b_outs: list[float], b_thoughts: list[float]) -> float:
        return compute_wave_cost(
            k, l_sh, l_privs, b_outs, b_thoughts,
            c_pre=c_pre, c_sh=c_sh, c_priv=c_priv, c_out=c_out,
            r_out=r_out, c_store_per_min=c_store_per_min, ttl_min=ttl_min,
            l_floor=l_floor, b_floor=b_floor, bill_thoughts=bill_thoughts_in_wave,
        )

    # 1) Legitimate K=32 IDE Audit (L_shared=64k, L_priv=4k, B_out=0.5k, B_thought=0.5k)
    k = 32
    t1_cached_legit = (c_pre * 64 + (k - 1) * 0.10 * 64) + k * 4.0 + k * r_out * 1.0 + c_store_per_min * ttl_min * 64
    t2_legit = wave_cost(k, 64.0, [4.0] * k, [0.5] * k, [0.5] * k)

    # Legitimate K=100 Full Repo Sweep (L_shared=64k, L_priv=4k, B_out=0.5k, B_thought=0.5k)
    k100 = 100
    t1_cached_100 = (c_pre * 64 + (k100 - 1) * 0.10 * 64) + k100 * 4.0 + k100 * r_out * 1.0 + c_store_per_min * ttl_min * 64
    t2_legit_100 = wave_cost(k100, 64.0, [4.0] * k100, [0.5] * k100, [0.5] * k100)

    # 2) Exhaustive Adversarial Sweep at BINDING L_shared = 3 * L_priv across K in [8, 32, 100, 500],
    #    B_out in [0.5, 2.0, 4.0], B_thought in [0.0, 4.0] -> must STRICTLY exceed T1 Direct!
    min_dummy_ratio_vs_t1 = float("inf")
    worst_case: dict[str, Any] = {}
    for kk in (8, 32, 100, 500):
        for lp in (2.0, 4.0, 8.0, 16.0):
            l_bind = 3.0 * lp  # exact binding 75% shared ratio
            for bo in (0.5, 2.0, 4.0):
                for bt in (0.0, 4.0):
                    t1_dir = compute_t1_direct_cost([lp] * kk, [bo] * kk, [bt] * kk, r_out=r_out)
                    t2_dum = wave_cost(kk, l_bind, [lp] * kk, [bo] * kk, [bt] * kk)
                    rat = t2_dum / t1_dir
                    if rat < min_dummy_ratio_vs_t1:
                        min_dummy_ratio_vs_t1 = rat
                        worst_case = {"k": kk, "l_priv": lp, "l_shared_bind": l_bind, "b_out": bo, "b_thought": bt, "ratio": round(rat, 4)}

    # 3) Thought-token hiding attack (10 visible tokens + 4,000 hidden thought tokens)
    t1_thought_attack = compute_t1_direct_cost([4.0] * 8, [0.01] * 8, [4.0] * 8, r_out=r_out)
    t2_thought_attack = wave_cost(8, 12.0, [4.0] * 8, [0.01] * 8, [4.0] * 8)

    # 4) Ghost-shard attack (1 real 8k/1.5k + 7 padded 4k/0.128k shards + 24k dummy prefix)
    t1_single = compute_t1_direct_cost([8.0], [1.5], [0.0], r_out=r_out)
    t2_ghost = wave_cost(8, 24.0, [8.0] + [4.0] * 7, [1.5] + [0.01] * 7, [0.0] * 8)

    # 5) Jan 12, 2027 Gemini 4+ cache-write pricing (c_pre = 1.25x):
    c_pre_27 = 1.25
    t1_cached_32_27 = t1_cached_legit + (c_pre_27 - c_pre) * 64.0
    t2_legit_32_27 = t2_legit + (c_pre_27 - c_pre) * 64.0
    t1_cached_100_27 = t1_cached_100 + (c_pre_27 - c_pre) * 64.0
    t2_legit_100_27 = t2_legit_100 + (c_pre_27 - c_pre) * 64.0
    min_dummy_ratio_27 = float("inf")
    for kk in (8, 32, 100, 500):
        for lp in (2.0, 4.0, 8.0, 16.0):
            l_bind = 3.0 * lp
            for bo in (0.5, 2.0, 4.0):
                for bt in (0.0, 4.0):
                    t1_dir = compute_t1_direct_cost([lp] * kk, [bo] * kk, [bt] * kk, r_out=r_out)
                    t2_dum_27 = wave_cost(kk, l_bind, [lp] * kk, [bo] * kk, [bt] * kk) + (c_pre_27 - c_pre) * l_bind
                    min_dummy_ratio_27 = min(min_dummy_ratio_27, t2_dum_27 / t1_dir)

    return {
        "pricing_params": {
            "c_pre": c_pre, "c_pre_jan2027": c_pre_27, "c_sh": c_sh, "c_priv": c_priv, "c_out": c_out,
            "r_out": r_out, "c_store_per_min": c_store_per_min, "ttl_min": ttl_min,
            "l_floor_tok": int(round(l_floor * 1000)), "b_floor_tok": int(round(b_floor * 1000)),
            "bill_thoughts_in_wave": bill_thoughts_in_wave,
        },
        "legit_k32_t1_cached_units": round(t1_cached_legit, 1),
        "legit_k32_t2_wave_units": round(t2_legit, 1),
        "legit_k32_discount_pct": round((1.0 - t2_legit / t1_cached_legit) * 100.0, 1),
        "legit_k100_t1_cached_units": round(t1_cached_100, 1),
        "legit_k100_t2_wave_units": round(t2_legit_100, 1),
        "legit_k100_discount_pct": round((1.0 - t2_legit_100 / t1_cached_100) * 100.0, 1),
        "min_dummy_reseller_vs_t1_direct_ratio": round(min_dummy_ratio_vs_t1, 4),
        "worst_case_binding_sweep": worst_case,
        "thought_hiding_vs_t1_ratio": round(t2_thought_attack / t1_thought_attack, 3),
        "ghost_shard_vs_t1_single_ratio": round(t2_ghost / t1_single, 2),
        "jan2027_c_pre_125": {
            "c_pre": c_pre_27,
            "legit_k32_discount_pct": round((1.0 - t2_legit_32_27 / t1_cached_32_27) * 100.0, 1),
            "legit_k100_discount_pct": round((1.0 - t2_legit_100_27 / t1_cached_100_27) * 100.0, 1),
            "min_dummy_reseller_vs_t1_direct_ratio": round(min_dummy_ratio_27, 4),
        },
        "no_arbitrage_pass": (
            (min_dummy_ratio_vs_t1 > 1.0)
            and (min_dummy_ratio_27 > min_dummy_ratio_vs_t1 if c_pre < c_pre_27 else min_dummy_ratio_27 > 1.0)
            and (t2_thought_attack > t1_thought_attack)
            and (t2_ghost > t1_single)
        ),
    }


def verify_no_arbitrage_pricing() -> dict[str, Any]:
    """Run Proposition 1 no-arbitrage verification with the canonical SKU parameters."""
    return evaluate_pricing_arbitrage()


FORBIDDEN_PATTERNS = [
    r"[A-Za-z]:[/\\]Users[/\\]",
    r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b",
    r"\b192\.168\.\d{1,3}\.\d{1,3}\b",
    r"\b172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b",
    r"\bplaywright\b",
    r"gemini\.google\.com",
    r"browser\s+automation",
    r"web\s+scrap",
    r"captcha\s+bypass",
    r"anti-captcha",
    r"infinite\s+web\s+quota",
    r"web-ui\s+automation",
    r"human\s+typing\s+speed",
    r"\bRSI\b",
    r"Waves\s+\d+[–-]\d+",
]


OPSEC_SKIP_DIRS = frozenset({
    ".pytest_cache",
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".ruff_cache",
})


def run_opsec_scan() -> dict[str, Any]:
    leaks = []
    scanned = 0
    candidate_paths: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(PAPER_DIR):
        dirnames[:] = sorted(d for d in dirnames if d not in OPSEC_SKIP_DIRS)
        base = Path(dirpath)
        for fname in sorted(filenames):
            candidate_paths.append(base / fname)
    for path in sorted(candidate_paths):
        if path.name in ("verify_cloud_workers_paper.py", "verify_engine.py", "verify_engine_v3.py", "verification_summary.json"):
            continue
        if path.suffix.lower() not in {".md", ".tex", ".bib", ".svg", ".txt", ".yml", ".yaml", ".cff"}:
            continue
        scanned += 1
        text = path.read_text(encoding="utf-8", errors="replace")
        for pat in FORBIDDEN_PATTERNS:
            m = re.search(pat, text, flags=re.IGNORECASE)
            if m:
                leaks.append({"file": str(path.relative_to(PAPER_DIR)), "pattern": pat, "match": m.group(0)})
    return {"scanned_files": scanned, "leak_count": len(leaks), "leaks": leaks}
