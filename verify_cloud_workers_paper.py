#!/usr/bin/env python3
"""CLI entrypoint for Cloud Stateless Workers Paper deterministic verifier (v5.1)."""
from __future__ import annotations

import json
from verify_engine_v3 import (
    FIG_DIR,
    PAPER_DIR,
    compute_client_scaling,
    compute_tpu_economics,
    run_opsec_scan,
    simulate_coupled_waves,
    verify_no_arbitrage_pricing,
)
from verify_parity_v4 import (
    check_algebraic_zero_arbitrage,
    check_api_spec_contract,
    check_bibtex_parity,
    check_numeric_parity,
)
from svg_builder_v3 import generate_svgs
from empirical_bench_audit import audit_empirical_dataset
from sensitivity_analysis import compute_sensitivity_report
from verify_external_facts import verify_external_facts_registry


def main() -> int:
    client = compute_client_scaling()
    tpu = compute_tpu_economics()
    sim = simulate_coupled_waves()
    pricing = verify_no_arbitrage_pricing()
    figs = generate_svgs(FIG_DIR, client, tpu, sim)
    opsec = run_opsec_scan()
    parity = check_numeric_parity(PAPER_DIR, client, tpu, sim, pricing)
    api_contract = check_api_spec_contract(PAPER_DIR)
    bibtex = check_bibtex_parity(PAPER_DIR)
    alg = check_algebraic_zero_arbitrage(pricing)
    empirical = audit_empirical_dataset()
    sensitivity = compute_sensitivity_report()
    external_facts = verify_external_facts_registry()

    all_ok = (
        opsec["leak_count"] == 0
        and pricing["no_arbitrage_pass"]
        and parity["pass"]
        and api_contract["pass"]
        and bibtex["pass"]
        and alg["pass"]
        and empirical["ok"]
        and sensitivity["ok"]
        and external_facts["ok"]
    )
    summary = {
        "ok": all_ok,
        "version": "5.1",
        "client_scaling": client,
        "tpu_economics": tpu,
        "coupled_wave_sim": sim,
        "no_arbitrage_pricing": pricing,
        "figures": figs,
        "opsec_scan": opsec,
        "numeric_parity": parity,
        "api_contract": api_contract,
        "bibtex_parity": bibtex,
        "algebraic_zero_arbitrage": alg,
        "empirical_benchmark_audit": empirical,
        "sensitivity_analysis": sensitivity,
        "external_facts_audit": external_facts,
    }
    (PAPER_DIR / "verification_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "ok": summary["ok"],
        "version": "5.1",
        "opsec_leaks": opsec["leak_count"],
        "numeric_parity": parity,
        "api_contract": api_contract,
        "bibtex_parity": bibtex,
        "algebraic_zero_arbitrage": alg["pass"],
        "no_arbitrage_min_ratio": pricing["min_dummy_reseller_vs_t1_direct_ratio"],
        "empirical_benchmark_ok": empirical["ok"],
        "empirical_total_calls": empirical.get("combined", {}).get("total_api_calls"),
        "sensitivity_analysis_ok": sensitivity["ok"],
        "external_facts_ok": external_facts["ok"],
        "external_facts_discrepancies": external_facts["discrepancy_count"],
    }, indent=2))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
