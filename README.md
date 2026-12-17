# The Missing Middle of Agentic Compute: Elastic Cloud-Side Stateless Worker Waves (`:streamFanoutWave`)

**Working Systems Paper v5.1** — Reproducible analytical & simulation suite (zero-dependency Python 3.12+ stdlib, `<2 s`, `pytest` suite, camera-ready LaTeX, 3 vector SVG figures).

- **1-Page Executive Memo (PM & Serving Summary):** [`executive_memo_antigravity_pm.md`](executive_memo_antigravity_pm.md)
- **Full Systems Paper (Markdown):** [`paper.md`](paper.md)
- **Camera-Ready LaTeX + BibTeX:** [`main.tex`](main.tex) + [`references.bib`](references.bib) (`21` references, 1:1 parity)
- **Deterministic Verifier & Simulator:** [`verify_cloud_workers_paper.py`](verify_cloud_workers_paper.py) + [`test_verifier.py`](test_verifier.py)

## Core Thesis

Frontier coding models execute on cloud TPUs and GPUs, yet multi-agent IDEs and terminal harnesses still orchestrate swarms as heavy local stateful processes—hitting two physical ceilings:
1. **Local Multi-Resource Ceiling:** Even an optimized Local RO Shared-LSP harness hits CPU/thermal saturation at `16` workers (`8` RW isolated-worktree IDE) on a 16 GiB / 8-core laptop and explodes to `16.39–58.77 GiB` RAM at `K=100`.
2. **Cloud TPU HBM Decode Ceiling:** Long-horizon stateful ReAct loops (`64k–346k` private KV) push a dense 70B BF16 proxy to OOM (`B_max = 0`) on `8x TPU v6e` (Trillium) and cut aggregate decode throughput `6.87x–45.07x` vs. bounded shared-prefix waves.

Layered atop Google's existing **Flex inference** (50% sheddable), **Deferred tier** (GA Nov 16, 2026), **Gemini 4+ 95% implicit cache reads**, and **Batch API** (24h non-SLA target), **Tier 2 Interactive Flex-Wave Execution (`:streamFanoutWave`)** supplies the missing atomic multi-shard pinned-prefix fan-out RPC:
- **Thin Local Control Plane:** `166.8 MiB` (`K=32`), `196.0 MiB` (`K=100`, `85.6x` less than Local RO / `307.0x` less than Local RW), `372.0 MiB` (`K=500`, `217.2x` less than Local RO) via pooled HTTP/2 streams.
- **Modeled TPU Efficiency (Open Sparse-MoE 16B/128B INT8 Proxy on `8x TPU v6e` MXU; FP8 on TPU7x Ironwood):** `4.93x–7.19x` fewer end-to-end prefill+decode+Reduce TPU-slice-seconds vs. 91-step stateful loops (`4.14x–7.50x` across MFU×imbalance grid; `4.20x–6.12x` for 2-round `R=2` waves; `2.20x–9.79x` on `4x TPU v5p` Dense-70B BF16).
- **5,000-Arrival Priority-Batch DES (`500` warm-up, 95% intervals):** `66.8–107.6 s` P95 off-peak (`35%` spare HBM) and `137.9–544.1 s` daytime peak (`15%` spare HBM) for `K=10–100` (interactive minute-scale turnaround vs. Batch API's non-SLA 24h target window), while exposing `HBM_SPARE_OOM` on Dense-BF16 at `15%` spare.
- **Algebraic Zero Dummy-Prefix Arbitrage (`Proposition 1`):** Discounting *only* amortized `shared_prefix` reads (`c_sh = 0.05x`) while holding `c_priv = c_out = 1.00x` everywhere with server-side thought billing yields `18.0%–19.8%` savings vs. `0.10x` Tier-1 Cached (`17.5%–19.6%` under Jan 12, 2027 `c_pre = 1.25x` cache writes) and proves `Delta C > 0` algebraically vs. Uncached Tier-1 Direct (numerical floor `1.0074x` at `c_pre=1.00x`, `1.0075x` at `c_pre=1.25x`).

## Figures

![Client Memory Wall](figures/fig1_client_memory_wall.svg)
![TPU HBM Dual-Roofline Advantage](figures/fig2_tpu_hbm_advantage.svg)
![Priority-Batch Wave Turnaround](figures/fig3_missing_middle_waves.svg)

## Reproduce in `<2 s`

```bash
python verify_cloud_workers_paper.py
pytest -q test_verifier.py
```

## License

Apache-2.0 (`LICENSE`).
