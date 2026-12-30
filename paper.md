# The Missing Middle of Agentic Compute: Elastic Cloud-Side Stateless Worker Waves for Zero-Local-Overhead IDE & CLI Swarms

**Author:** Ilia Pikalov *(Independent Systems Researcher)*  
**Date:** December 10, 2026  
**Status:** Working Systems Paper v5.1 — Reproducible Analytical & Simulation Suite (`verify_cloud_workers_paper.py`, Python 3.12+ stdlib-only, `~22 s`, `python -m pytest -v` suite, 3 vector SVG figures)  
**Target Audience:** Agentic IDE/CLI Runtime Architects, Inference Serving & TPU Fleet Engineers, Trust & Safety Leads, and AI Platform Product Leaders

---

## Abstract

Frontier coding models execute on cloud TPUs and GPUs, yet multi-agent IDEs and terminal harnesses still orchestrate swarms as heavy local stateful processes. That topology collides with two physical ceilings: standard developer laptops hit CPU/thermal saturation at `16` read-only local workers (`8` isolated-worktree write workers) while consuming `16.39–58.77 GiB` RAM at `K=100`, and long-horizon stateful ReAct loops bloat unamortized private KV caches (`64k–346k` tokens) that starve cloud TPU decode capacity.

Google already offers **Flex inference** (synchronous sheddable 50% discount tier), **Gemini Batch API** (50% off, asynchronous 24-hour target turnaround, non-SLA), SDK `ServiceTier` `"deferred"` support for background workloads, and **Gemini 4+ 95% implicit cache reads** (`c_sh = 0.05×`). Yet all of these remain **single-request, per-turn primitives**—missing an atomic, pinned-prefix, multi-shard server-side fan-out RPC: **Tier-2 Interactive Flex-Wave Execution (`:streamFanoutWave`)** layered directly atop 50%-discounted Flex/Batch sheddable capacity and SDK `ServiceTier` `"deferred"` pools. Splitting decomposable read-only map-reduce passes into a **Thin Local Control Plane** (`<200 MiB` RAM at `K=100` via pooled HTTP/2 streams) and an **Elastic Cloud Read-Only Cognitive Plane** (`RO_STATELESS`, `tools: []`, `store: false`, length-capped structured JSON spans, pinned immutable `shared_prefix`) yields three analytical and simulation results—grounded in official TPU v5p/v6e specifications and a companion black-box live-API micro-benchmark (`2,357` calls on `gemini-3.8-flash` measuring Intent-to-Treat pass rate, USD, and latency):

1. **Client & End-to-End TPU Efficiency (Analytical Dual-Roofline + $O(L^2)$ Prefill + Stage-2 Reduce):** On a 16 GiB / 8-core laptop, under **modeled full-IDE/LSP engineering estimates (`780 + 160*K MiB`)**, the Thin Control Plane orchestrates `K=32`, `100`, and `500` workers in **`166.8 MiB`**, **`196.0 MiB`**, and **`372.0 MiB`** (**`35.4×–85.6×` less modeled RAM** than Local RO Shared-LSP across `K=32..100`, `217.2×` at `K=500`; `307.0×` less than Local RW at `K=100`); our reproducible OS benchmark (`measure_client_ram.py`) independently measures bare-Python linear worker growth vs. flat coordinator RAM at **`18.83×–55.41×` (Linux PSS)** and **`24.57×–49.18×` (Windows PrivateUsage)**. Modeling an open **Sparse-MoE 16B/128B INT8 proxy** on `8× TPU v6e` (Trillium; native `1,836 TOPs` INT8 MXU—native FP8 applies to `TPU7x Ironwood`)—with MoE all-to-all dispatch, FFN expert imbalance, causal $O(L^2)$ prefill, and Stage-2 Reduce—a `64k+8k` Cloud Wave consumes **`4.93×` fewer modeled TPU-slice-seconds** than a utopian `100%`-cache-hit 91-step stateful loop (`47.27 s` vs. `233.24 s`) and **`7.19×` fewer** at `85%` prefix cache hit (`339.65 s`), spanning **`4.14×–5.56×` (`ρ=1.00`) / `6.78×–7.50×` (`ρ=0.85`)** across MFU (`25%–45%`) and imbalance (`1.0×–1.5×`) sensitivity grids (`4.20×–6.12×` for 2-round sequential waves `R=2`; `1.03×–1.16×` on median 32-step sessions). On `4× TPU v5p` (**Dense-70B BF16 proxy**), long-horizon waves save **`2.20×–5.57×`** at `8k` shards and **`3.88×–9.79×`** at `4k` audit shards while exposing the dense prefill inversion (`0.67×` at `ρ=1.00`) on short 32-step dense tasks.
2. **Priority-Batch Discrete-Event Simulation (`5,000` Arrivals, `500` Warm-Up, 95% CIs):** Subtracting `shared_prefix` from spare HBM reveals that `8× v6e` Dense-BF16 hits **`HBM_SPARE_OOM`** at `15%` daytime spare headroom, proving daytime Tier-2 waves require **8-bit Sparse-MoE (INT8 on v6e / FP8 on TPU7x Ironwood) or Prefill/Decode (P/D) disaggregation**. On an 8-replica `8× v6e` INT8 MoE pool with multi-tenant Poisson contention, stochastic Tier-1 eviction recomputation, and Stage-2 Reduce, `K=10–100` waves (`q=0.98`) complete in **`66.8–107.6 s` P95** off-peak (`137.9–544.1 s` daytime peak)—interactive minute-scale turnaround versus Batch API's asynchronous 24-hour target window.
3. **Zero Dummy-Prefix Arbitrage Pricing & Security Boundary:** Aligning shared-prefix reads to Gemini 4+'s `95%` cache discount (`c_sh = 0.05×`), fixing **`c_priv = c_out = 1.00×` everywhere** with server-side thought-token billing and TTL rent, and enforcing `K >= 8` plus a `>=15 s` wave barrier delivers **`18.0%–19.8%` savings** vs. `0.10×` Tier-1 Cached (`17.5%–19.6%` under Google's announced Jan 12, 2027 default `1.25×` implicit cache-write rate, `c_pre = 1.25×`, with per-turn opt-out via `cache_control={'mode': 'off'}`) while **algebraically proving** $\Delta C > 0$ against Uncached Tier-1 Direct for all unrelated queries (numerical floor `1.0074×` at `c_pre=1.00×` and **`1.0075×`** at `c_pre=1.25×`, thought-hiding `1.085×`, ghost-shard `5.20×`). On security, `tools: []` blocks remote tool execution, while Stage-2 Reduce relies on span/enum-bounded JSON schemas paired with CaMeL-style control/data isolation and human/sandboxed diff approval against indirect prompt injection.

---

## 1. Introduction: The Fat-Client Paradox in Cloud-Hosted AI

Agentic software engineering is shifting from single-turn completion to parallel multi-agent swarms (Yao et al., 2023; Yang et al., 2024; Xia et al., 2024). Yet prevailing IDE and terminal harnesses—Antigravity `/swarm`, Gemini CLI, Claude Code, and Codex CLI—retain a heavy desktop topology where each worker runs as a local stateful process owning language runtimes, language servers, git worktrees, and append-only histories.

This topology hits two coupled walls: (1) **Client Saturation**—even `8–16` local workers saturate a 16 GiB / 8-core laptop in CPU thermals, RAM, and file watchers despite neural inference running in the cloud; and (2) **Serving-Side KV Inefficiency**—long-horizon stateful ReAct loops replay quadratic prefixes ($\Theta(\eta \Delta N^2)$) and pin `64k–346k` tokens of unamortized private KV cache per session in TPU HBM.

Layered above Google's existing 50%-discounted **Flex inference** (synchronous sheddable single-turn tier) and **Gemini Batch API** (50% off, asynchronous 24-hour target) alongside SDK `ServiceTier` `"deferred"` support, **Tier 2 Interactive Flex-Wave Execution (`:streamFanoutWave`)** adds the missing multi-shard pinned-prefix fan-out RPC: a first-class, metered, zero-arbitrage cloud read-only cognitive plane tailored strictly to **decomposable read-only map-reduce passes** (PR security sweeps, invariant checks, migration audits, edge-case test synthesis), leaving coupled multi-file editing to Tier-1 loops.

---

## 2. Wall 1: Affine PSS/CoW Client Cost Model & HTTP/2 Split-Plane (Observation 1)

Linearly multiplying per-worker RSS overstates local memory by double-counting Copy-on-Write (CoW) shared binary pages and conflating read-only sweeps with isolated-worktree write agents. We separate local baselines using an **affine PSS/CoW + multi-resource cost model** (**modeled full-IDE/LSP engineering estimates**, `780 + 160*K MiB` for Local RO; companion reproducible OS benchmark `measure_client_ram.py` measures real bare-Python linear worker growth vs. flat coordinator RAM at `18.83×–55.41×` Linux PSS and `24.57×–49.18×` Windows PrivateUsage, while full-IDE/LSP empirical OS PSS validation is scoped to Phase 1):

- **Local RO Shared-Index Harness** *(apples-to-apples read-only baseline on one immutable commit SHA)*: `M_RO(N) = 180 MiB (CoW) + 600 MiB (shared LSP/SCIP) + N * 160 MiB (Private_Dirty)`, bounded by `P_RO^max = min(P_ram, floor(cores / 0.5), P_inotify)`.
- **Local RW Isolated-Worktree IDE Swarm** *(divergent write agents needing per-worktree LSP/watchers)*: `M_RW(N) = 180 MiB + N * 600 MiB`, bounded by `P_RW^max = min(P_ram, cores, P_inotify)`.
- **Thin Local Control Plane + Cloud Stateless Plane**: `C(K) = ceil(K / 100)` pooled HTTP/2+TLS connections (respecting GFE/Envoy `SETTINGS_MAX_CONCURRENT_STREAMS = 100`), with local memory `M_cloud(K) = 140 MiB + (12 + 0.08*K) MiB [64k spine/AST/JSON spike] + C(K) * 1.0 MiB + K * 0.35 MiB (358.4 KiB/stream)`, bounded by `P_cloud^max = min(P_ram, 100 * C_max, P_fd)` (`C_max = 10 -> 1,000` streams safely under macOS/Linux FD limits).

**Observation 1 (Multi-Resource Binding Regimes).** *Under modeled full-IDE/LSP engineering estimates (`780 + 160*K MiB` Local RO) on a 16 GiB / 8-core laptop (8.5 GiB available), Local RO Shared-LSP (`16` effective workers vs. `49` RAM cap) and Local RW IDE (`8` effective vs. `14` RAM cap) hit the **CPU/thermal ceiling first**, whereas scaling to `K = 100` breaks RAM outright (`16.39 GiB` RO, `58.77 GiB` RW). By contrast, the Thin Control Plane orchestrates `K = 32` in `166.8 MiB` (**`35.4×` less modeled RAM** than Local RO), `K = 100` in `196.0 MiB` (**`85.6×` less than Local RO**, **`307.0×` less than Local RW**), and `K = 500` across `5` pooled HTTP/2 connections in `372.0 MiB` (**`217.2×` less than Local RO**). Reproducible OS measurements in `measure_client_ram.py` confirm the same linear-vs-flat scaling on bare-Python processes (`18.83×–55.41×` Linux PSS, `24.57×–49.18×` Windows PrivateUsage).*

**Table 1** *(deterministic analytical cost model, `verify_cloud_workers_paper.py` v5.1)*:

| Developer Machine Profile | Avail. RAM / Cores | Local Container Eff. | Local RW IDE Eff. (RAM cap) | Local RO Shared-LSP Eff. (RAM cap) | Cloud H2 Pooled Max (`C_max=10`) | Local RAM: `K=32` / `100` / `500` Cloud |
|---|---:|---:|---:|---:|---:|---:|
| Thin Ultrabook / Chromebook (`8 GiB, 4c`) | `3.5 GiB / 4c` | **2** | **4** (`5`) | **8** (`17`) | **1,000** | `167` / `196` / `372 MiB` |
| Standard Dev Laptop (`16 GiB, 8c`) | `8.5 GiB / 8c` | **6** | **8** (`14`) | **16** (`49`) | **1,000** | `167` / `196` / `372 MiB` |
| Pro Dev Workstation (`32 GiB, 12c`) | `22.0 GiB / 12c` | **9** | **12** (`37`) | **24** (`135`) | **1,000** | `167` / `196` / `372 MiB` |
| Heavy Workstation (`64 GiB, 16c`) | `50.0 GiB / 16c` | **12** | **16** (`85`) | **32** (`315`) | **1,000** | `167` / `196` / `372 MiB` |

![Figure 1: Multi-Resource Client Ceiling vs HTTP/2 Pooled Cloud Plane](figures/fig1_client_memory_wall.svg)

---

## 3. Wall 2: Dual-Roofline TPU v5p & TPU v6e (Trillium) Physics (Theorems 2 & 3)

### 3.1 Transparent Open Proxies & Hardware Spec Accounting

Because proprietary Gemini layer dimensions are non-public, all TPU numbers below are **analytical projections** over open-weight proxies: (a) **Dense-70B GQA-8** (`80L, d=8192`, `50%` decode/prefill MFU, BF16 KV `327,680 B/tok`, MLA `92,160 B/tok`, INT8 KV `+8%` per-channel/metadata safety margin `176,947 B/tok`) and (b) **Sparse-MoE 16B-active / 128B-total INT8** (`64L, d=6144`, `128 GB` resident INT8 W8A8 weights, `16 GB` active per token via coupon-collector occupancy $W_{\mathrm{eff}}(B) = W_{\mathrm{tot}}(1 - (1-a)^B)$, INT8+8% KV `141,558 B/tok`, **`1.25×` effective active-parameter imbalance factor $\gamma_{\mathrm{imbal}}$**, **`2.56 ms/step` MoE EP/TP all-to-all dispatch** (`0.04 ms/layer`), and `25%` grouped-GEMM decode MFU / `35%` prefill MFU). TP ICI AllReduce overheads are $t_{\mathrm{AR}} = 0.35\text{ ms}$ (`4× v5p`), $0.45\text{ ms}$ (`8× v6e` Dense), and $0.50\text{ ms}$ (`8× v6e` MoE). Hardware specs follow official Google Cloud TPU documentation (Google Cloud, 2025–2026): `4× TPU v5p` (`380 GiB` usable HBM, `11,060 GB/s`, `1,836 TFLOPs` BF16) and `8× TPU v6e Trillium` (`256 GiB` physical / `250 GiB` usable HBM at `31.25 GiB`/chip after `0.75 GiB`/chip firmware reservation, plus an explicit `16 GiB` slice XLA/activation reserve tested across `12/16/20 GiB`; `1,638 GB/s`/chip = `13,104 GB/s` decimal BW; `7,344 TFLOPs` BF16 / `14,688 TOPs` native INT8 MXU; note that TPU v6e MXUs natively support BF16 and INT8 rather than native FP8—native FP8 MXU execution applies to `TPU7x Ironwood`, while 1-byte weight/KV HBM footprints are identical).

### 3.2 Theorem 2: Physically Bounded Dual Roofline

With achievable HBM BW efficiency $\eta_{\mathrm{BW}} = 0.75$, effective decode MFU $\eta_{\mathrm{MFU}}$, FFN expert imbalance $\gamma_{\mathrm{imbal}}$, TP ICI AllReduce $t_{\mathrm{AR}}$, and MoE all-to-all $t_{\mathrm{A2A}}$:

$$B_{\max} = \left\lfloor \frac{M_{\mathrm{pool}} - L_{\mathrm{shared}} s_{\mathrm{KV}}}{L_{\mathrm{priv}} s_{\mathrm{KV}}} \right\rfloor, \qquad t_{\mathrm{step}}(B) = \max\!\left(\frac{W_{\mathrm{eff}}(B) + L_{\mathrm{shared}} s_{\mathrm{KV}} + B L_{\mathrm{priv}} s_{\mathrm{KV}}}{\eta_{\mathrm{BW}} \mathcal{B}_{\mathrm{HBM}}},\; \frac{B \big(2 \gamma_{\mathrm{imbal}} N_{\mathrm{act}} + 4 n_l d (L_{\mathrm{shared}} + L_{\mathrm{priv}})\big)}{\eta_{\mathrm{MFU}} \mathcal{F}_{\mathrm{peak}}}\right) + t_{\mathrm{AR}} + t_{\mathrm{A2A}} \qquad (2)$$

**Table 2** *(exact dual-roofline analytical projections; every cell mechanically checked by `verify_cloud_workers_paper.py` v5.1)*:

| TPU Slice & Open Proxy | Workload Regime | $B_{\max}$ | Step ms | Modeled $R_{\max}$ | Bottleneck | Ratio vs. Stateful 346k |
|---|---|---:|---:|---:|---|---:|
| `4× TPU v5p` Dense-70B BF16 | Stateful `64k` *(median IDE)* | `11` | `45.71` | `240.7 tok/s` | `HBM_BW` | `5.36×` |
| `4× TPU v5p` Dense-70B BF16 | Stateful `346k` *(long ReAct)* | `2` | `44.58` | `44.9 tok/s` | `HBM_BW` | `1.00×` |
| `4× TPU v5p` Dense-70B BF16 | **Cloud Wave (`64k+8k`)** | **`85`** | `47.32` | **`1,796.1 tok/s`** | `HBM_BW` | **`40.00×`** *(`7.46×` vs 64k)* |
| `8× TPU v6e` Dense-70B BF16 | Stateful `346k` *(near-OOM)* | **`0`** | `—` | **`0.0` (16 GiB res.)** | `OOM` | *Sens: `1/0/0` at `12/16/20 GiB`* |
| `8× TPU v6e` Dense-70B BF16 | **Cloud Wave (`64k+8k`)** | **`33`** | `25.89` | **`1,274.5 tok/s`** | `HBM_BW` | *Unlocks v6e BF16* |
| `8× TPU v6e` Dense-70B INT8+8% | Stateful `346k` → **Wave (`64k+8k`)** | `2` → **`117`** | `20.04` / `26.01` | `99.8` → **`4,498.4 tok/s`** | `HBM_BW` | **`45.07×`** |
| `4× TPU v5p` Dense-70B MLA | Stateful `346k` → **Wave (`64k+8k`)** | `7` → **`324`** | `44.15` / `117.98` | `158.5` → **`2,746.3 tok/s`** | `COMPUTE_ROOFLINE` | **`17.33×`** *(compute-bounded)* |
| `8× TPU v6e` **Sparse-MoE INT8+8%** | Stateful `64k` *(median)* → **`346k`** | `13` → `2` | `26.06` / `16.09` | `498.8` / `124.3 tok/s` | `HBM_BW` | `4.01×` / `1.00×` |
| `8× TPU v6e` **Sparse-MoE INT8+8%** | **Cloud Wave (`64k+8k`)** | **`98`** | `28.59` | **`3,427.6 tok/s`** | `HBM_BW` | **`27.58×`** *(`6.87×` vs 64k)* |

![Figure 2: Dual-Roofline Decode Throughput](figures/fig2_tpu_hbm_advantage.svg)

### 3.3 Theorem 3: End-to-End $O(L^2)$ Prefill, Sensitivity Intervals & Multi-Round (`R=2`) Waves

Charging exact causal prefill FLOPs $F_{\mathrm{prefill}}(P, \Delta) = 2 \gamma_{\mathrm{imbal}} N_{\mathrm{act}} \Delta + 4 n_l d \Delta(P + \Delta/2)$, propagating `mfu_override` (`dec_MFU = 0.5 × pf_MFU` for MoE grouped-GEMM decode, e.g., `17.5%` decode MFU at `35%` prefill MFU—invariant on step time because MoE decode remains deeply HBM-BW bound), charging `1.15×` ragged-stream + remainder-batch decay, and charging full **Stage-2 Reduce synthesis** (`8k + K×350` in, `1,500` out):

**Table 3** *(modeled end-to-end TPU-slice-seconds; `verify_cloud_workers_paper.py` v5.1)*:

| Slice & Open Proxy | Baseline Regime (MFU) | Stateful `ρ=1.00` E2E | Stateful `ρ=0.85` E2E | Cloud Wave (+Reduce) E2E | E2E Speedup (`ρ=1.00` / `ρ=0.85`) |
|---|---|---:|---:|---:|---:|
| **`8× TPU v6e` Sparse-MoE INT8+8%** | **Long 91-step (`64k+8k`, 35% pf / 17.5% dec MFU)** | `233.24 s` | `339.65 s` | **`47.27 s`** (`23.41` pf + `23.86` dec) | **`4.93×` / `7.19×`** |
| **`8× TPU v6e` Sparse-MoE INT8+8%** | **Sensitivity Grid (`MFU 25–45% × Imb 1.0–1.5×`)** | `—` | `—` | *9-point grid* | **`4.14×–5.56×` / `6.78×–7.50×`** |
| **`8× TPU v6e` Sparse-MoE INT8+8%** | **2-Round Multi-Hop Wave (`R=2`, 45+46 shards, 2× Reduce)** | `233.24 s` | `339.65 s` | **`55.53 s`** | **`4.20×` / `6.12×`** |
| **`8× TPU v6e` Sparse-MoE INT8+8%** | **Median 32-step (`32k+4k`, 35% pf / 17.5% dec MFU)** | `21.62 s` | `24.27 s` | **`21.00 s`** (`3.04` pf + `17.95` dec) | **`1.03×` / `1.16×`** |
| `4× TPU v5p` Dense-70B BF16 | Long 91-step (`64k+8k`, 50% MFU) | `781.31 s` | `1,972.29 s` | **`354.36 s`** (`286.44` pf + `67.92` dec) | **`2.20×` / `5.57×`** |
| `4× TPU v5p` Dense-70B BF16 | Long 91-step (`64k+8k`, 35%–65% MFU) | `729.8–876.9 s` | `1,646–2,578 s` | **`288.3–477.1 s`** | **`1.84×–2.53×` / `5.40×–5.71×`** |
| `4× TPU v5p` Dense-70B BF16 | Long 91-step (`64k+4k` audit, 50% MFU) | `781.31 s` | `1,972.29 s` | **`201.36 s`** (`153.30` pf + `48.06` dec) | **`3.88×` / `9.79×`** |
| `4× TPU v5p` Dense-70B BF16 | Median 32-step (`32k+4k`, 50% MFU) | `55.81 s` | `95.15 s` | **`83.65 s`** *(dense prefill bound)* | **`0.67×` (inversion) / `1.14×`** |

---

## 4. The Missing Middle: Priority-Batch DES, Preemption & Product Architecture

### 4.1 Why Not Existing Flex Inference, SDK Deferred Tier, Batch API, or Firecracker MicroVMs?

Google already ships complementary 50%-discounted cloud primitives—**Flex inference** (synchronous 50% sheddable capacity) and **Gemini Batch API** (50% off, asynchronous **24-hour target turnaround** without SLA credits; practical runs vary from minutes to hours)—alongside SDK `ServiceTier` `"deferred"` support. Crucially, Flex and SDK `"deferred"` tiers remain **single-request per-turn primitives**—an IDE fan-out of `K=100` workers still has to manage 100 independent client lifecycles, lacks atomic pinned-prefix wave admission (`HBM_SPARE_OOM` protection) and server-enforced straggler quorum, and risks cache-eviction thrashing. `:streamFanoutWave` is the **atomic multi-shard wave RPC built directly on top of 50%-discounted Flex/Batch sheddable capacity and SDK `ServiceTier` `"deferred"` pools**. Conversely, Firecracker microVMs (Agache et al., 2020) target untrusted shell execution. Diff-scoped PR security sweeps, cross-module invariant audits, migration checks, and edge-case test synthesis are **pure read-only cognitive analysis** (`tools: []`, zero microVMs), with local `pytest`/compiler gates executed once after Stage-2 synthesis and human/sandboxed diff approval.

### 4.2 Multi-Tenant Priority-Batch Discrete-Event Simulation (`5,000` Arrivals, `500` Warm-Up, 95% CIs)

Because preemptive Tier-1 eviction, continuous batching, and wave barriers violate textbook M/G/c independence, `verify_cloud_workers_paper.py` v5.1 runs a **state-dependent multi-tenant priority-batch DES** over **`5,000` Poisson wave arrivals** (`500` warm-up discarded; `4,500` steady-state samples with nominal empirical order-statistic 95% intervals on P95—noting correlated peak queues warrant multi-seed/batch-means CIs for strict coverage) across an 8-replica pool tracking per-replica `free_at` clocks (`bg_util = 45%` peak / `25%` off-peak), exact spare-HBM subtraction `b_eff = floor((spare_frac * kv_pool_gib - shared_gib) / priv_gib)`, batch-exact decode with Tier-1 co-batch drag (`0.65×` / `0.85×`), stochastic Tier-1 eviction recomputation (`25%` / `5%`), Stage-2 Reduce, and **both** `quorum = 0.98` and `quorum = 1.00`:

- **Hardware Capacity Discovery (`HBM_SPARE_OOM`):** On `8× TPU v6e` Dense-70B BF16 at `15%` daytime spare (`15.5 GiB`), a `20.0 GiB` shared prefix **cannot fit (`b_eff = 0`, `HBM_SPARE_OOM`)**. Daytime Tier-2 waves **physically require 8-bit Sparse-MoE (INT8 on v6e / FP8 on TPU7x Ironwood)** (`b_eff = 7` at `15%` spare; `b_eff = 29` at `35%` spare) or **Prefill/Decode disaggregation** (Zhong et al., 2024; Patel et al., 2024; Qin et al., 2025) with peak HBM admission control (`429` / dynamic TTL cap when spare HBM `<= 15%`).

**Table 4** *(Priority-batch DES P95 turnaround `[nominal 95% interval]` including queueing, eviction recompute & Stage-2 Reduce, `4,500` steady-state waves; compared qualitatively against Batch API's non-SLA 24-hour target window)*:

| Wave Size ($K$) | `8× v6e` INT8 MoE Off-Peak (`35%`, `q=0.98` `[CI]` / `1.00`) | `8× v6e` INT8 MoE Daytime Peak (`15%`, `q=0.98` `[CI]` / `1.00`) | `4× v5p` Dense Off-Peak (`35%`, `q=0.98`) | Operational Regime |
|---:|---:|---:|---:|---|
| `K = 10` | **`66.8 s`** `[66.5, 67.3]` / `66.8 s` | **`137.9 s`** `[135.7, 140.1]` / `137.9 s` | `240.0 s` | Interactive IDE |
| `K = 32` *(Hero IDE sweep)* | **`81.3 s`** `[80.7, 81.9]` / `81.3 s` | **`230.5 s`** `[226.0, 236.9]` / `230.5 s` | `381.8 s` | Interactive IDE / PR |
| `K = 50` | **`90.1 s`** `[89.6, 90.8]` / `93.6 s` | **`309.4 s`** `[302.2, 318.8]` / `320.3 s` | `405.7 s` | PR Security Sweep |
| `K = 100` | **`107.6 s`** `[103.6, 112.1]` / `113.6 s` | **`544.1 s`** `[524.3, 560.1]` / `566.3 s` | `572.3 s` | Full-Repo Pre-Merge |
| `K = 250` *(CI sweep)* | **`175.0 s`** `[171.8, 178.8]` / `186.5 s` | `1,226.0 s` `[1,182.9, 1,261.5]` / `1,294.4 s` | `929.9 s` | Async CI Gate |
| `K = 500` *(Monorepo CI)* | **`330.1 s`** `[324.6, 336.0]` / `352.6 s` | `2,433.7 s` `[2,353.1, 2,503.0]` / `2,582.9 s` | `1,747.3 s` | Monorepo Nightly CI |

![Figure 3: Multi-Tenant Priority-Batch DES Wave Turnaround](figures/fig3_missing_middle_waves.svg)

---

## 5. Zero Dummy-Prefix Arbitrage Pricing & Enterprise Security Boundaries

### 5.1 Proposition 1 (Zero Dummy-Prefix Arbitrage vs. Uncached Tier-1 Direct)

Discounting private input or output tokens below Tier-1 Direct (`c_priv < 1.0` or `c_out < 1.0`) creates a binding reseller arbitrage loophole (for example, `c_priv = 0.70×` at `K=100, L_shared = 3*L_priv` yields `~12.1%` net dummy-prefix profit). We eliminate private-token discounting completely and price waves strictly via immutable server-side SKU multipliers:

$$C_{\mathrm{wave}} = c_{\mathrm{pre}} L_{\mathrm{shared}} + c_{\mathrm{store}} L_{\mathrm{shared}} \cdot \mathrm{TTL} + \sum_{i=1}^{K} \Big(\mathbb{1}_{i\ge 2}\, c_{\mathrm{sh}} L_{\mathrm{shared}} + c_{\mathrm{priv}} \max(L_{\mathrm{priv},i}, L_{\mathrm{floor}}) + c_{\mathrm{out}} r_{\mathrm{out}} \max(B_{\mathrm{out},i} + B_{\mathrm{thought},i}, B_{\mathrm{floor}})\Big) \qquad (4)$$

with **Immutable Server-Side SKU Parameters (held fixed across all Flex-Wave pools):** `c_pre = 1.00×`, `c_sh = 0.05×` (amortized `shared_prefix` reads *only*), **`c_priv = c_out = 1.00×` everywhere**, `c_store = 0.002/min` (`5 min` TTL = `0.01×`, plus dynamic peak HBM admission control / `429` backpressure when spare HBM `<= 15%`), `L_floor = 1,024`, `B_floor = 128`, `K >= 8`, `L_shared / (L_shared + L_priv) >= 0.75`, `max/median skew <= 2.0`, org-level pinned-hash caps (anti-Sybil), and a `>=15 s` server-side wave barrier. Any off-peak preemption benefit is expressed strictly via **queue priority / SLA credits**, never via `c_priv < 1.00×`.

**Proposition 1 (Non-Dominance vs. Uncached Tier-1 Direct for Unrelated Queries).** *Let uncached Tier-1 Direct cost for $K$ unrelated queries (having no genuine shared prefix) be $C_{\mathrm{direct}} = \sum_{i=1}^{K} \big(L_{\mathrm{priv},i} + r_{\mathrm{out}}(B_{\mathrm{out},i} + B_{\mathrm{thought},i})\big)$. Whenever $c_{\mathrm{priv}} \ge 1$, $c_{\mathrm{out}} \ge 1$, $c_{\mathrm{pre}} > 0$, $c_{\mathrm{sh}} > 0$, $c_{\mathrm{store}} \ge 0$, and $L_{\mathrm{shared}} > 0$, then $\Delta C = C_{\mathrm{wave}} - C_{\mathrm{direct}} > 0$ universally for all $K \ge 1$ and all non-negative $(L_{\mathrm{priv},i}, B_{\mathrm{out},i}, B_{\mathrm{thought},i})$.*

*Proof.* Subtracting $C_{\mathrm{direct}}$ term-by-term from Eq. (4) yields:

$$\Delta C = \underbrace{\big(c_{\mathrm{pre}} + (K-1)c_{\mathrm{sh}} + c_{\mathrm{store}}\mathrm{TTL}\big)L_{\mathrm{shared}}}_{> 0} + \sum_{i=1}^{K}\underbrace{\big(c_{\mathrm{priv}}\max(L_{\mathrm{priv},i}, L_{\mathrm{floor}}) - L_{\mathrm{priv},i}\big)}_{\ge 0} + \sum_{i=1}^{K}\underbrace{r_{\mathrm{out}}\big(c_{\mathrm{out}}\max(B_{\mathrm{out},i} + B_{\mathrm{thought},i}, B_{\mathrm{floor}}) - (B_{\mathrm{out},i} + B_{\mathrm{thought},i})\big)}_{\ge 0} > 0.$$

Since $\max(x, x_{\mathrm{floor}}) \ge x$ and $c_{\mathrm{priv}}, c_{\mathrm{out}} \ge 1$, every private and output+thought term is non-negative while the leading dummy-prefix term is strictly positive for $L_{\mathrm{shared}} > 0$. $\square$

- **Numerical Sanity Checks (`verify_cloud_workers_paper.py` v5.1):** Exhaustive sweep at binding `L_shared = 3*L_priv` (`K in [8..500]`, `L_priv in [2k..16k]`, `B_out in [0.5k..4k]`, `B_thought in [0, 4k]`) confirms **`min ratio = 1.0074 > 1.000`** at `c_pre = 1.00×` (rising to **`1.0075`** under Google's announced Jan 12, 2027 default `1.25×` implicit cache-write rate, `c_pre = 1.25×`, with per-turn opt-out via `cache_control={'mode': 'off'}`, which strictly strengthens $\Delta C > 0$); thought-token hiding (`4,000` thought tokens inside a `10`-token JSON output) pays **`1.085×`** Tier-1 Direct; ghost-shard padding (`1` real `8k/1.5k` prompt + `7` padded shards) pays **`5.20×`** Tier-1 Single.
- **Corollary 1 (Tier-1 Cached Trade-Off & Subscription UX):** Against `0.10×` Tier-1 Cached (Gemini 3 baseline), `c_sh = 0.05×` (matching Gemini 4+'s `95%` implicit cache read rate) delivers **`18.0%` savings** at `K=32` (`451.8` vs. `551.0`) and **`19.8%` savings** at `K=100` (`1,281.4` vs. `1,598.2`); under the Jan 12, 2027 default `1.25×` implicit cache-write rate (`c_pre = 1.25×`, with per-turn opt-out via `cache_control={'mode': 'off'}`), amortized wave savings remain **`17.5%`** (`K=32`) and **`19.6%`** (`K=100`). Multi-tenant async SaaS sharing a genuine domain rubric may substitute Tier-1 Cached for Flex-Waves only by accepting the **`>=15 s` wave barrier** and **preemptible latency SLA**—an explicit, capacity-matched trade-off rather than interactive cannibalization. Subscription seats (AI Ultra / Code Assist) **auto-chunk waves to `K <= 32` by default** under OAuth-gated monthly token caps, with explicit `--metered-fanout` opt-in for `K > 32` (preventing mid-PR UX cliffs).

### 5.2 Enterprise InfoSec & Prompt-Injection Containment Boundaries

Vertex AI / Code Assist Enterprise deployments enforce **(1) IAM-derived, strictly tenant-isolated KV-cache namespaces**, **(2) VPC-SC, CMEK & contractual ZDR** (`store: false`), and **(3) transport-level `untrusted_data_fence` + strict span/enum-bounded JSON schemas** (`maxLength` capped rationales, integer line refs, enum severity) with `tools: []`. *Honest boundary:* unlike full dual-LLM capability isolation (**CaMeL**; Debenedetti et al., 2025), transport fencing alone does **not** eliminate indirect prompt injection inside extracted text directed at Stage-2 Reduce or human reviewers (Greshake et al., 2023); production deployments should keep worker schemas predominantly span/enum-typed and pair `:streamFanoutWave` with CaMeL-style reducer isolation and mandatory sandboxed/human diff approval before any local `pytest` or shell execution.

---

## 6. Related Work, Empirical Grounding & Threats to Validity

### 6.1 Positioning Against Serving Engines & Prefix Fan-Out Systems

Existing serving runtimes—including **SGLang** (`fork/join` client prefix fan-out API; Zheng et al., 2024)—already expose intra-cluster shared-prefix execution. Our distinct contribution is the **multi-tenant cloud split-plane contract**: uniting a pooled HTTP/2 thin IDE control plane (`<200 MiB`), streaming backpressure/idempotency, daytime spare-HBM admission boundaries, and Proposition 1's zero-dummy-prefix FinOps pricing layer above those serving engines:

| System / Prior Art | Primary Layer | Prefix Sharing / KV Disagg. | Client RAM Relief | Zero-Arbitrage Billing Contract | Key Delta vs. `:streamFanoutWave` |
|---|---|---|---|---|---|
| **vLLM / APC** (Kwon et al., 2023) | Serving engine | PagedAttention + APC | No | No | Implicit cache reuse; no wave barrier or FinOps contract |
| **Orca / Sarathi-Serve** (Yu et al., 2022; Agrawal et al., 2024) | Serving scheduler | Iteration batching / chunked prefill | No | No | Micro-scheduling primitive; complementary beneath `:streamFanoutWave` |
| **Prompt Cache / Hydragen** (Gim et al., 2024; Juravsky et al., 2024) | Serving kernels | Reusable modules / batched shared prefix | No | No | Kernel-level shared-prefix execution; lacks IDE split-plane & pricing rules |
| **SGLang (`fork/join`, RadixAttention)** (Zheng et al., 2024) | Serving runtime + API | Radix tree KV reuse + client `fork/join` | No | No | Exposes prefix fan-out API; lacks multi-tenant FinOps zero-arbitrage, HTTP/2 IDE thin plane & peak HBM barrier |
| **DistServe / Splitwise / Mooncake** (Zhong et al., 2024; Patel et al., 2024; Qin et al., 2025) | Cluster disaggregation | P/D disaggregation & KV pool | No | No | Directly resolves our `HBM_SPARE_OOM` finding for daytime Tier-2 pools |
| **Firecracker** (Agache et al., 2020) | Compute isolation | N/A (MicroVM) | Partial | N/A | Targets untrusted code execution; unnecessary for `tools: []` cognitive sweeps |
| **Agentless** (Xia et al., 2024) | Agentic workflow | N/A | No | No | Shows non-ReAct pipelines excel at localization/repair; lacks cloud wave API |
| **CaMeL** (Debenedetti et al., 2025) | Agent security | N/A | No | No | Dual-LLM capability isolation; complements `:streamFanoutWave` at Stage-2 Reduce |
| **`:streamFanoutWave` (This Paper)** | **Split-plane API + Serving + FinOps** | **Pinned wave + P/D-ready** | **Yes (`<200 MiB` at `K=100`)** | **Yes (Prop. 1 proof)** | **Unifies thin IDE control plane, streaming idempotency & zero-arbitrage FinOps** |

### 6.2 Companion Live-API Empirical Grounding & Threats to Validity

Companion clean-room Phase-1 black-box micro-benchmark (*Breaking the Private-KV Wall*, Preprint v14.0; `2,357` live calls on the `gemini-3.8-flash` API snapshot, December 2026, `$5.85`, 16-file executable `pytest` repos, billed at standard Tier-1 Direct/Cached API rates):
- On the decomposable `LOC+SEC` localization/security subset (**`n=120`** paired tasks: 60 `LOC` + 60 `SEC`, within **`N=180`** total Protocol A tasks alongside 60 `COUP` tasks; independently recomputed from raw JSONL in `empirical_bench_audit.py`), stateless fan-out lifted **Intent-to-Treat (ITT)** pass rate **`90.00% -> 98.33%`** (**`108/120 -> 118/120`**; one-sided Tango non-inferiority $z = 4.95$, $p = 3.76 \times 10^{-7} < 10^{-6}$; exact two-sided McNemar superiority $p = 0.006348$ on discordant pairs $b=11, c=1$), cut USD **`1.86×–1.97×`** and wall latency **`2.84×–2.93×`**, and eliminated $B_{\mathrm{out}}=2{,}048$ reasoning truncations across all `N=180` Protocol A tasks (**`0/180`** vs. **`20/180`**, exact two-sided McNemar $p = 1.91 \times 10^{-6}$).
- On tightly coupled `COUP` mutations, **stateful won on USD (`0.879×` API-OK)**, mandating a **Hybrid Controller** (`Tier 1` for coupled/short tasks `D > 3` or `N < N*`; `Tier 2` strictly for decomposable read-only sweeps).

**Threats to Validity:**
1. **Analytical/Simulation Projections vs. Live Fleet Telemetry:** Tables 1–4 are deterministic analytical and priority-batch DES projections over open-weight proxies—not live Google TPU fleet traces. Proprietary MoE routing, MLA compression, and live P/D scheduling require Phase-1 internal validation; the `2,357` live calls validate black-box client/API behavior only.
2. **Synthetic Micro-Benchmark Scope:** The 16-file `pytest` suite requires SWE-bench Verified (`k=3`) validation on real OSS monorepos in Phase 1.
3. **Static Snapshot Recall Loss (`tools: []`):** Pure read-only waves over a `64k` spine cannot replace multi-hop symbol navigation on giant monorepos without `R >= 2` rounds (Table 3) or Tier-1 fallback.
4. **Statistical Independence:** Paired significance tests (one-sided Tango non-inferiority $p = 3.76 \times 10^{-7} < 10^{-6}$; exact two-sided McNemar $p = 0.006348$ for `LOC+SEC` pass rate and $p = 1.91 \times 10^{-6}$ for truncations) on shared repo templates may carry mild task clustering; Phase-1 evaluation should report cluster-bootstrapped confidence intervals.

**Data Provenance & Logging Limitations:** The clean-room Apache-2.0 benchmark collection harness is bundled in [`benchmarks/stateless_fanout_bench/`](benchmarks/stateless_fanout_bench/) (16-cell factorial protocol, statistical primitives, 180-task scaffold, and fail-closed `OfficialAPIAdapter` / `DeterministicReplayAdapter`) alongside the pre-flight verification and audit artifacts in [`data/live_api_results/`](data/live_api_results/) (`manifest.json`, `protocol_a_precheck.json`, `protocol_b_precheck.json`, `live_public_api_full_audit.json`). Genuine dataset-level capture metadata records `model_version = gemini-3.8-flash` (Gemini Developer REST API `v1beta/interactions`, Standard Tier-1, `thinking_level=low`) and capture date `2026-12-08` (UTC archive window `2026-12-08T04:36:52Z`–`2026-12-08T07:06:13Z`). However, **per-call UTC wall timestamps (`timestamp_utc`), raw provider HTTP `request_id`s, and per-row `model_version` response headers were not persisted in the original raw JSONL logs** (which logged run/call latency, token usage, realized USD, HTTP 429 counts, and executable pass/fail verdicts only; the original ad-hoc live REST runner script was also not archived). The historical `2,357`-call JSONL files are preserved byte-identical without retroactive fabrication; capturing per-call timestamps and provider `request_id`s requires re-running the paid live API benchmark using the upgraded `RunTelemetry` schema (`require_live_provenance()`) in `benchmarks/stateless_fanout_bench/protocol.py`.

---

## 7. Hardened `:streamFanoutWave` API Contract, SDK Ergonomics & 2-Phase Pilot

The streaming contract (`:streamFanoutWave?alt=ndjson` / gRPC bidi) enforces UUIDv7 `idempotency_key` (24h TTL), IAM-derived `tenant_kv_namespace` (omitted from untrusted payload), immutable server-side thought-token billing (read-only in response `usage_metadata`), hard spend caps (`max_wave_cost_micros`), zero floor-billing on `5xx`/provider-evicted shards, peak HBM admission control (`429` / dynamic TTL cap), `pin_for_wave_ttl_seconds >= min_barrier_seconds + timeout_seconds + 60`, and strict span/enum-bounded inline JSON schemas (`K >= 8` enforced):

```json
{
  "endpoint": "POST /v1beta/models/gemini-3.8-flash:streamFanoutWave?alt=ndjson",
  "idempotency_key": "0193f1a2-7c00-7000-8000-000000000001",
  "priority": "FLEX_WAVE_OPPORTUNISTIC",
  "shared_prefix": {
    "cached_content": "cachedContents/repo-spine-sha256-9a3f81c2",
    "untrusted_data_fence": true,
    "pin_for_wave_ttl_seconds": 375
  },
  "worker_defaults": {
    "execution_tier": "RO_STATELESS",
    "tools": [],
    "store": false,
    "max_private_input_tokens": 8192,
    "generation_config": {
      "max_thought_tokens": 1536,
      "min_answer_tokens": 512,
      "max_output_tokens": 2048,
      "response_mime_type": "application/json",
      "response_schema": {
        "type": "object",
        "required": ["shard_id", "severity", "category", "line_refs", "rationale"],
        "properties": {
          "shard_id": { "type": "string", "maxLength": 32 },
          "severity": { "type": "string", "enum": ["P0", "P1", "P2", "NONE"] },
          "category": { "type": "string", "enum": ["AUTH", "SQL", "SSRF", "SECRET", "RETRY", "LEAK", "SCHEMA", "TEST"] },
          "line_refs": { "type": "array", "items": { "type": "integer" }, "maxItems": 16 },
          "rationale": { "type": "string", "maxLength": 240 }
        }
      }
    }
  },
  "shards": [
    { "shard_id": "auth-01", "lens_id": "SEC_AUTH_BOUNDARY", "input": "diff:src/auth/jwt.py" },
    { "shard_id": "sql-02",  "lens_id": "DB_TX_ISOLATION",   "input": "diff:src/db/tx.py" },
    { "shard_id": "net-03",  "lens_id": "SSRF_EGRESS",       "input": "diff:src/net/http.py" },
    { "shard_id": "cfg-04",  "lens_id": "SECRET_BOUNDARY",   "input": "diff:src/config/env.py" },
    { "shard_id": "rpc-05",  "lens_id": "IDEMPOTENCY_RETRY", "input": "diff:src/rpc/client.py" },
    { "shard_id": "mem-06",  "lens_id": "RESOURCE_LEAK",     "input": "diff:src/worker/pool.py" },
    { "shard_id": "api-07",  "lens_id": "SCHEMA_BACKCOMPAT", "input": "diff:src/api/routes.py" },
    { "shard_id": "tst-08",  "lens_id": "EDGE_TEST_SYNTH",   "input": "diff:tests/test_auth.py" }
  ],
  "wave_policy": {
    "min_barrier_seconds": 15,
    "timeout_seconds": 300,
    "quorum_fraction": 0.98,
    "on_quorum_reached": "CANCEL_STRAGGLERS_UNBILLED",
    "on_midwave_eviction": "REPREFILL_PROVIDER_ABSORBED",
    "max_reprefills": 1,
    "max_wave_cost_micros": 5000000,
    "max_inflight_shards": 16,
    "peak_hbm_admission": "REJECT_429_OR_CLAMP_TTL"
  }
}
```

*(Vertex AI deployments address `/v1/projects/{project}/locations/{location}/publishers/google/models/{model}:streamFanoutWave` with IAM-derived tenant KV isolation. **Server-enforced ceilings** override client requests: `quorum_fraction >= 0.95` with buffered per-shard emission—no unbilled partial deltas—and actual pre-cancel token billing or org-level unbilled-cancel caps on cancelled stragglers; `timeout_seconds <= 600`; `max_reprefills <= 1`; `on_midwave_eviction` and `peak_hbm_admission` enforced by SKU policy; and mid-wave `max_wave_cost_micros` aborts bill completed + in-flight generated tokens. Response `usage_metadata` returns `thought_tokens_billed_as_output: true`, `evicted_unbilled_shards`, and `cancelled_straggler_shards`.)*

**SDK Ergonomics & Safe Pre-Egress Redaction (`google-genai` Python & `@google/genai` TypeScript):** Client-side redaction hooks MUST operate strictly on parsed JSON **string values** (via high-entropy / known key-prefix detectors such as `AIza`, `sk-`, `Bearer`), never raw regex over serialized JSON keys:

```python
async for ev in await client.aio.models.fanout_wave_stream(
    model="gemini-3.8-flash", idempotency_key=uuid7_str, shards=shards,
    wave_policy={"max_inflight_shards": 16, "max_wave_cost_micros": 5_000_000},
    redact_value_hook=safe_json_string_redactor,  # parsed string values only
):
    reducer.ingest(ev.shard_result, ev.usage_delta)
```

```typescript
for await (const ev of ai.models.fanoutWaveStream({
  model: "gemini-3.8-flash", idempotencyKey: uuid7, shards, signal: ac.signal,
  wavePolicy: { maxInflightShards: 16, maxWaveCostMicros: 5_000_000 },
})) { reducer.ingest(ev.shardResult, ev.usageDelta); }
```

**Systems Integration Advantage & 2-Phase Pilot:** Vertically combining TPU v6e/Ironwood serving, native 1M–2M Context Caching, zero-upload pinned repo indexes in IDE/Cloud Workstations, and local compiler/test verification enables a clean two-phase rollout:
1. **Phase 1 (Internal Dogfood — `antigravity audit --wave`, `K = 10–50`):** Benchmark live MoE TPU-slice-seconds against SGLang/vLLM APC baselines, validate empirical OS PSS client overhead, calibrate daytime `15%` HBM watermarks on P/D-disaggregated pools, and run cluster-bootstrapped SWE-bench Verified (`k=3`) evaluations.
2. **Phase 2 (AI Studio / Vertex AI Flex-Wave Beta):** Ship `:streamFanoutWave` with zero-dummy-prefix metered pricing (`c_priv = c_out = 1.00×`, `c_sh = 0.05×`), IAM-derived tenant KV isolation, VPC-SC/ZDR, and auto-chunked (`K <= 32`) subscription seat caps with `--metered-fanout` opt-in.

---

## References

- Agache, A., et al. (2020). *Firecracker: Lightweight Virtualization for Serverless Applications.* USENIX NSDI 2020.
- Agrawal, A., et al. (2024). *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve.* USENIX OSDI 2024.
- Debenedetti, E., et al. (2025). *Defeating Prompt Injections by Design (CaMeL).* arXiv:2503.18813.
- DeepSeek-AI. (2024). *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model.* arXiv:2405.04434.
- Gim, I., et al. (2024). *Prompt Cache: Modular Attention Reuse for Low-Latency Inference.* MLSys 2024.
- Google Cloud Documentation. (2025–2026). *TPU v5p and TPU v6e (Trillium) System Architecture Specifications.*
- Google AI for Developers. (2025–2026). *Gemini API Batch Mode and Context Caching Pricing & Documentation.*
- Greshake, K., et al. (2023). *Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection.* ACM AISec.
- Juravsky, J., et al. (2024). *Hydragen: High-Throughput LLM Inference with Shared Prefixes.* arXiv:2402.05099.
- Kahn, G. (1974). *The Semantics of a Simple Language for Parallel Programming.* IFIP Congress.
- Kwon, W., et al. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP 2023.
- Little, J. D. C. (1961). *A Proof for the Queuing Formula: $L = \lambda W$.* Operations Research, 9(3), 383–387.
- Patel, P., et al. (2024). *Splitwise: Efficient Generative LLM Inference Using Phase Splitting.* ACM/IEEE ISCA 2024.
- Qin, R., et al. (2025). *Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot.* USENIX FAST 2025.
- Valiant, L. G. (1990). *A Bridging Model for Parallel Computation.* Communications of the ACM, 33(8), 103–111.
- Xia, C. S., et al. (2024). *Agentless: Demystifying LLM-based Software Engineering Agents.* arXiv:2407.01489.
- Yang, J., et al. (2024). *SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering.* NeurIPS 2024.
- Yao, S., et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models.* ICLR 2023.
- Yu, G.-I., et al. (2022). *Orca: A Distributed Serving System for Transformer-Based Generative Models.* USENIX OSDI 2022.
- Zheng, L., et al. (2024). *SGLang: Efficient Execution of Structured Language Model Programs.* NeurIPS 2024.
- Zhong, Y., et al. (2024). *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving.* OSDI 2024.
