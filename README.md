# The Missing Middle of Agentic Compute: Elastic Cloud-Side Stateless Worker Waves (`:streamFanoutWave`)

**Working Systems Paper v5.1** — Reproducible analytical, simulation, and empirical audit suite (zero-dependency Python 3.12+ stdlib, `~22 s` full verification including 5,000-arrival DES + CW1/CW4/CW5 audits, `python -m pytest -v` suite, camera-ready LaTeX, 3 vector SVG figures).

- **1-Page Executive Memo (PM & Serving Summary):** [`executive_memo_antigravity_pm.md`](executive_memo_antigravity_pm.md)
- **Full Systems Paper (Markdown):** [`paper.md`](paper.md)
- **Camera-Ready LaTeX + BibTeX:** [`main.tex`](main.tex) + [`references.bib`](references.bib) (`21` references, 1:1 parity)
- **Deterministic Verifier & Test Suite:** [`verify_cloud_workers_paper.py`](verify_cloud_workers_paper.py) + [`test_verifier.py`](test_verifier.py) + `tests/` + `benchmarks/stateless_fanout_bench/test_bench.py` (`python -m pytest -v`, `47` tests)
- **Empirical Live-API Benchmark, Harness & Auditor (CW1 / CW7):** [`data/live_api_results/`](data/live_api_results/) (`2,357` sanitized `gemini-3.8-flash` calls, `manifest.json`, precheck & full-audit JSONs) + [`benchmarks/stateless_fanout_bench/`](benchmarks/stateless_fanout_bench/) (clean-room benchmark protocol, statistical primitives, 180-task scaffold, fail-closed adapters) + [`empirical_bench_audit.py`](empirical_bench_audit.py)
- **Reproducible OS Client RAM Benchmark (CW2):** [`measure_client_ram.py`](measure_client_ram.py) (live OS PSS/RSS/PrivateUsage measurement vs. modeled full-IDE/LSP estimates)
- **Sensitivity & Adversarial Crossover Analysis (CW4):** [`sensitivity_analysis.py`](sensitivity_analysis.py) (client RAM, TPU E2E inversion, DES spare-HBM OOM cliffs, and no-arbitrage boundaries)
- **Live Official Google Docs Fact Registry & Audit (CW5):** [`external_facts_registry.json`](external_facts_registry.json) + [`EXTERNAL_FACTS_AUDIT.md`](EXTERNAL_FACTS_AUDIT.md) (validated by [`verify_external_facts.py`](verify_external_facts.py))

## Core Thesis

Frontier coding models execute on cloud TPUs and GPUs, yet multi-agent IDEs and terminal harnesses still orchestrate swarms as heavy local stateful processes—hitting two physical ceilings:
1. **Local Multi-Resource Ceiling:** Even an optimized Local RO Shared-LSP harness hits CPU/thermal saturation at `16` workers (`8` RW isolated-worktree IDE) on a 16 GiB / 8-core laptop and explodes to `16.39–58.77 GiB` RAM at `K=100`.
2. **Cloud TPU HBM Decode Ceiling:** Long-horizon stateful ReAct loops (`64k–346k` private KV) push a dense 70B BF16 proxy to OOM (`B_max = 0`) on `8x TPU v6e` (Trillium) and cut aggregate decode throughput `6.87x–45.07x` vs. bounded shared-prefix waves.

Layered atop Google's existing 50%-discounted **Flex inference** (synchronous sheddable) and **Batch API** (50% off, 24h non-SLA target), SDK `ServiceTier` `"deferred"` support, and **Gemini 4+ 95% implicit cache reads**, **Tier 2 Interactive Flex-Wave Execution (`:streamFanoutWave`)** supplies the missing atomic multi-shard pinned-prefix fan-out RPC:
- **Thin Local Control Plane (Modeled Full-IDE/LSP Estimates, `780 + 160*K MiB`):** `166.8 MiB` (`K=32`, `35.4x` less modeled RAM than Local RO), `196.0 MiB` (`K=100`, `85.6x` less than Local RO / `307.0x` less than Local RW), `372.0 MiB` (`K=500`, `217.2x` less than Local RO) via pooled HTTP/2 streams. Reproducible OS measurements in [`measure_client_ram.py`](measure_client_ram.py) confirm bare-Python linear worker growth vs. flat coordinator RAM at `18.83x–55.41x` (Linux PSS) and `24.57x–49.18x` (Windows PrivateUsage).
- **Modeled TPU Efficiency (Open Sparse-MoE 16B/128B INT8 Proxy on `8x TPU v6e` MXU; FP8 on TPU7x Ironwood):** `4.93x–7.19x` fewer end-to-end prefill+decode+Reduce TPU-slice-seconds vs. 91-step stateful loops (`4.14x–7.50x` across MFU×imbalance grid; `4.20x–6.12x` for 2-round `R=2` waves; `2.20x–9.79x` on `4x TPU v5p` Dense-70B BF16).
- **5,000-Arrival Priority-Batch DES (`500` warm-up, 95% intervals):** `66.8–107.6 s` P95 off-peak (`35%` spare HBM) and `137.9–544.1 s` daytime peak (`15%` spare HBM) for `K=10–100` (interactive minute-scale turnaround vs. Batch API's non-SLA 24h target window), while exposing `HBM_SPARE_OOM` on Dense-BF16 at `15%` spare.
- **Algebraic Zero Dummy-Prefix Arbitrage (`Proposition 1`):** Discounting *only* amortized `shared_prefix` reads (`c_sh = 0.05x`) while holding `c_priv = c_out = 1.00x` everywhere with server-side thought billing yields `18.0%–19.8%` savings vs. `0.10x` Tier-1 Cached (`17.5%–19.6%` under Google's Jan 12, 2027 default `1.25x` implicit cache-write rate, `c_pre = 1.25x`, with per-turn opt-out via `cache_control={'mode': 'off'}`) and proves `Delta C > 0` algebraically vs. Uncached Tier-1 Direct (numerical floor `1.0074x` at `c_pre=1.00x`, `1.0075x` at `c_pre=1.25x`).
- **Companion Live-API Empirical Audit ([`empirical_bench_audit.py`](empirical_bench_audit.py), `2,357` calls, `$5.85`):** On the `n=120` decomposable `LOC+SEC` subset (`108/120 -> 118/120`, `90.00% -> 98.33%` ITT pass rate) within `N=180` total Protocol A tasks (`0/180` vs. `20/180` truncations, exact McNemar `p = 1.91e-6`), one-sided Tango non-inferiority gives `z = 4.95, p = 3.76e-7 < 10^-6` and exact two-sided McNemar superiority gives `p = 0.006348` (`1.86x–1.97x` lower USD, `2.84x–2.93x` faster).

## Figures

![Client Memory Wall](figures/fig1_client_memory_wall.svg)
![TPU HBM Dual-Roofline Advantage](figures/fig2_tpu_hbm_advantage.svg)
![Priority-Batch Wave Turnaround](figures/fig3_missing_middle_waves.svg)

## Data Provenance & Logging Limitations

- **Bundled Harness & Prechecks:** [`benchmarks/stateless_fanout_bench/`](benchmarks/stateless_fanout_bench/) provides the clean-room Apache-2.0 benchmark protocol, statistical primitives, 180-task scaffold, and fail-closed `OfficialAPIAdapter` / `DeterministicReplayAdapter` (unit-tested in `pytest`), while [`data/live_api_results/`](data/live_api_results/) bundles `manifest.json`, `protocol_a_precheck.json`, `protocol_b_precheck.json`, and `live_public_api_full_audit.json`.
- **Genuine Capture-Level Metadata:** Dataset-level provenance records `model_version = gemini-3.8-flash` (Gemini Developer REST API `v1beta/interactions`, Standard Tier-1, `thinking_level=low`) and capture date `2026-12-08` (UTC archive window `2026-12-08T04:36:52Z`–`2026-12-08T07:06:13Z`).
- **Explicit Raw-Log Omissions (No Fabrication):** Per-call UTC wall timestamps (`timestamp_utc`), raw provider HTTP `request_id`s, and per-row `model_version` headers were **not persisted** in the original raw JSONL logs (which recorded latency, token usage, realized USD, HTTP 429 counts, and pass/fail verdicts only; the original ad-hoc live REST runner script was also not archived). Historical JSONL files remain byte-identical and unfabricated (`per_call_timestamps_recorded: false`, `provider_request_ids_recorded: false` in `manifest.json`); future paid re-runs enforce all three fields via `RunTelemetry.require_live_provenance()` in `benchmarks/stateless_fanout_bench/protocol.py`.

## Reproduce in `~22 s`

Clean-clone verification runs the full analytical engine, 5,000-arrival priority-batch DES, SVG regeneration, and CW1/CW4/CW5 audits in `~22 s` (Python 3.12+ stdlib only):

```bash
python verify_cloud_workers_paper.py
python -m pytest -v
python measure_client_ram.py
```

## License

Apache-2.0 (`LICENSE`).
