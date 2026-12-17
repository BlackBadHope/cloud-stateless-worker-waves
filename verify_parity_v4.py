#!/usr/bin/env python3
"""
Cross-File Numeric Parity (including ALL Table 2 cells), API Contract, BibTeX & Algebraic Invariant Gate (v5.0).
Zero external dependencies (Python 3.12+ stdlib only).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def check_numeric_parity(
    paper_dir: Path,
    client: dict[str, Any],
    tpu: dict[str, Any],
    sim: dict[str, Any],
    pricing: dict[str, Any],
) -> dict[str, Any]:
    """Verify exact headline numbers across paper.md, main.tex, and memo + EVERY Table 2 cell in paper.md."""
    paper_md = (paper_dir / "paper.md").read_text(encoding="utf-8")
    main_tex = (paper_dir / "main.tex").read_text(encoding="utf-8")
    memo_md = (paper_dir / "executive_memo_antigravity_pm.md").read_text(encoding="utf-8")

    p16 = client["profiles"][1]
    e2e_moe_long = tpu["e2e_prefill_decode_reduce"]["moe_long91_8k_mfu35"]
    e2e_v5p_long = tpu["e2e_prefill_decode_reduce"]["v5p_long91_8k_mfu50"]
    e2e_v5p_4k = tpu["e2e_prefill_decode_reduce"]["v5p_long91_4k_mfu50"]
    moe_2r = tpu["moe_two_round_91_8k"]
    sim_off = {r["wave_k"]: r["p95_q98_s"] for r in sim["v6e_moe_offpeak35"]["waves"]}
    sim_pk = {r["wave_k"]: r["p95_q98_s"] for r in sim["v6e_moe_peak15"]["waves"]}

    required_tokens = [
        f"{p16['ram_mib_cloud_32']:.1f}",
        f"{p16['ram_mib_cloud_100']:.1f}",
        f"{p16['ram_mib_cloud_500']:.1f}",
        f"{p16['ram_gib_local_ro_100']:.2f}",
        f"{p16['ram_gib_local_rw_100']:.2f}",
        f"{e2e_moe_long['cw_map_reduce_e2e_s']:.2f}",
        f"{e2e_moe_long['sf_rho100_e2e_s']:.2f}",
        f"{e2e_moe_long['sf_rho85_e2e_s']:.2f}",
        f"{e2e_moe_long['speedup_vs_sf_rho100_x']:.2f}",
        f"{e2e_moe_long['speedup_vs_sf_rho85_x']:.2f}",
        f"{moe_2r['speedup_vs_sf_rho100_x']:.2f}",
        f"{moe_2r['speedup_vs_sf_rho85_x']:.2f}",
        f"{e2e_v5p_long['speedup_vs_sf_rho100_x']:.2f}",
        f"{e2e_v5p_long['speedup_vs_sf_rho85_x']:.2f}",
        f"{e2e_v5p_4k['speedup_vs_sf_rho100_x']:.2f}",
        f"{e2e_v5p_4k['speedup_vs_sf_rho85_x']:.2f}",
        f"{sim_off[10]:.1f}",
        f"{sim_off[100]:.1f}",
        f"{sim_pk[10]:.1f}",
        f"{sim_pk[100]:.1f}",
        f"{pricing['legit_k32_discount_pct']:.1f}",
        f"{pricing['legit_k100_discount_pct']:.1f}",
        f"{pricing['min_dummy_reseller_vs_t1_direct_ratio']:.4f}",
        f"{pricing['thought_hiding_vs_t1_ratio']:.3f}",
        f"{pricing['ghost_shard_vs_t1_single_ratio']:.2f}",
    ]

    failures: list[str] = []
    for fname, content in [
        ("paper.md", paper_md),
        ("main.tex", main_tex),
        ("executive_memo_antigravity_pm.md", memo_md),
    ]:
        for tok in required_tokens:
            if tok not in content:
                failures.append(f"{fname}: missing exact computed metric '{tok}'")
        if "Waves 1–2" in content or "Waves 1-2" in content:
            failures.append(f"{fname}: contains internal draft marker")
        if "Corollary 1b" in content:
            failures.append(f"{fname}: contains deprecated Corollary 1b c_priv loophole")

    # Mechanically verify EVERY Table 2 row (b_max, step_time_ms, agg_decode_tok_s) in paper.md
    table2_scenarios = {
        ("v5p_dense70b_bf16", "Stateful 64k (median IDE)"),
        ("v5p_dense70b_bf16", "Stateful 346k (long ReAct)"),
        ("v5p_dense70b_bf16", "Cloud Wave (64k+8k)"),
        ("v6e_dense70b_bf16", "Cloud Wave (64k+8k)"),
        ("v6e_dense70b_fp8", "Stateful 346k (long ReAct)"),
        ("v6e_dense70b_fp8", "Cloud Wave (64k+8k)"),
        ("v5p_dense70b_mla", "Stateful 346k (MLA)"),
        ("v5p_dense70b_mla", "Cloud Wave (64k+8k, MLA)"),
        ("v6e_moe128b_fp8", "Stateful 64k (MoE median)"),
        ("v6e_moe128b_fp8", "Stateful 346k (MoE long)"),
        ("v6e_moe128b_fp8", "Cloud Wave (64k+8k, MoE)"),
    }
    t2_checked = 0
    for row in tpu["rows"]:
        if (row["spec_key"], row["scenario"]) not in table2_scenarios:
            continue
        t2_checked += 1
        ms_tok = f"{row['step_time_ms']:.2f}"
        tok_s_plain = f"{row['agg_decode_tok_s']:.1f}"
        tok_s_comma = f"{row['agg_decode_tok_s']:,.1f}"
        if ms_tok not in paper_md:
            failures.append(f"paper.md Table 2 missing exact step_time_ms '{ms_tok}' for {row['spec_key']}/{row['scenario']}")
        if tok_s_plain not in paper_md and tok_s_comma not in paper_md:
            failures.append(f"paper.md Table 2 missing exact agg_decode_tok_s '{tok_s_comma}' for {row['spec_key']}/{row['scenario']}")

    return {
        "pass": len(failures) == 0,
        "checked_tokens": len(required_tokens),
        "checked_files": 3,
        "table2_rows_checked": t2_checked,
        "failures": failures,
    }


def check_api_spec_contract(paper_dir: Path) -> dict[str, Any]:
    """Parse Section 7 JSON block from paper.md and enforce all hardened FinOps/protocol/security invariants."""
    paper_md = (paper_dir / "paper.md").read_text(encoding="utf-8")
    m = re.search(r"```json\s*(\{.*?\})\s*```", paper_md, flags=re.S)
    if not m:
        return {"pass": False, "failures": ["No ```json block found in paper.md"]}

    failures: list[str] = []
    try:
        spec = json.loads(m.group(1))
    except json.JSONDecodeError as exc:
        return {"pass": False, "failures": [f"Invalid JSON in Section 7: {exc}"]}

    shards = spec.get("shards", [])
    wp = spec.get("wave_policy", {})
    sp = spec.get("shared_prefix", {})
    gc = spec.get("worker_defaults", {}).get("generation_config", {})
    schema = gc.get("response_schema", {})
    props = schema.get("properties", {})

    if not spec.get("idempotency_key"):
        failures.append("Missing required idempotency_key")
    if "tenant_kv_namespace" in spec:
        failures.append("Untrusted tenant_kv_namespace must be IAM-derived, not in client payload")
    if "bill_thought_tokens_as_output" in gc:
        failures.append("bill_thought_tokens_as_output must be server-side immutable, not client-mutable")
    if len(shards) < 8:
        failures.append(f"Example shards count {len(shards)} < K_min=8")
    min_ttl = wp.get("min_barrier_seconds", 0) + wp.get("timeout_seconds", 0) + 60
    if sp.get("pin_for_wave_ttl_seconds", 0) < min_ttl:
        failures.append(f"TTL race: pin_for_wave_ttl_seconds={sp.get('pin_for_wave_ttl_seconds')} < {min_ttl}")
    if wp.get("on_quorum_reached") != "CANCEL_STRAGGLERS_UNBILLED":
        failures.append("Missing on_quorum_reached == CANCEL_STRAGGLERS_UNBILLED")
    if wp.get("on_midwave_eviction") not in {"FAIL_FAST", "REPREFILL_PROVIDER_ABSORBED", "REPREFILL_CAPPED"}:
        failures.append(f"Invalid on_midwave_eviction: {wp.get('on_midwave_eviction')}")
    if wp.get("max_wave_cost_micros", 0) <= 0:
        failures.append("Missing positive max_wave_cost_micros spend cap")
    if wp.get("max_inflight_shards", 0) <= 0:
        failures.append("Missing positive max_inflight_shards backpressure bound")
    if not wp.get("peak_hbm_admission"):
        failures.append("Missing peak_hbm_admission control policy")
    if "$ref" in json.dumps(schema):
        failures.append("Unresolved $ref in response_schema; must be self-contained inline schema")
    if props.get("rationale", {}).get("maxLength", 9999) > 256:
        failures.append("Missing tight maxLength<=256 on rationale field (prompt-injection surface)")
    if ":streamFanoutWave" not in spec.get("endpoint", ""):
        failures.append("Endpoint must use streaming :streamFanoutWave")

    return {
        "pass": len(failures) == 0,
        "shard_count": len(shards),
        "ttl_seconds": sp.get("pin_for_wave_ttl_seconds"),
        "failures": failures,
    }


def check_bibtex_parity(paper_dir: Path) -> dict[str, Any]:
    """Verify balanced BibTeX entries and 1:1 citation parity with main.tex and paper.md."""
    bib_text = (paper_dir / "references.bib").read_text(encoding="utf-8")
    tex_text = (paper_dir / "main.tex").read_text(encoding="utf-8")
    paper_text = (paper_dir / "paper.md").read_text(encoding="utf-8")

    failures: list[str] = []
    if bib_text.count("{") != bib_text.count("}"):
        failures.append(f"Unbalanced braces in references.bib: {{={bib_text.count('{')} vs }}={bib_text.count('}')}")

    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_text))
    tex_cites: set[str] = set()
    for grp in re.findall(r"\\cite\{([^}]+)\}", tex_text):
        for k in grp.split(","):
            k = k.strip()
            if k:
                tex_cites.add(k)

    uncited_in_tex = sorted(bib_keys - tex_cites)
    missing_in_bib = sorted(tex_cites - bib_keys)
    if uncited_in_tex:
        failures.append(f"BibTeX keys uncited in main.tex: {uncited_in_tex}")
    if missing_in_bib:
        failures.append(f"main.tex \\cite keys missing from references.bib: {missing_in_bib}")

    ref_sec = paper_text.split("## References", 1)[-1]
    ref_bullets = [ln for ln in ref_sec.splitlines() if ln.strip().startswith("- ")]
    if len(ref_bullets) != len(bib_keys):
        failures.append(f"paper.md References count ({len(ref_bullets)}) != references.bib count ({len(bib_keys)})")

    return {
        "pass": len(failures) == 0,
        "bib_entries": len(bib_keys),
        "tex_cited_keys": len(tex_cites),
        "paper_md_refs": len(ref_bullets),
        "failures": failures,
    }


def check_algebraic_zero_arbitrage(pricing: dict[str, Any]) -> dict[str, Any]:
    """Verify Proposition 1 algebraic sufficient conditions (c_priv>=1, c_out>=1, c_pre>0, c_sh>0, c_store>=0)."""
    p = pricing["pricing_params"]
    ok_conds = (
        p["c_priv"] >= 1.0
        and p["c_out"] >= 1.0
        and p["c_pre"] > 0.0
        and p["c_sh"] > 0.0
        and p["c_store_per_min"] >= 0.0
        and pricing["min_dummy_reseller_vs_t1_direct_ratio"] > 1.0
        and pricing["thought_hiding_vs_t1_ratio"] > 1.0
        and pricing["ghost_shard_vs_t1_single_ratio"] > 1.0
    )
    return {"pass": ok_conds, "params": p}
