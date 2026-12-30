#!/usr/bin/env python3
"""
CW5 tests: Live-verified external Google documentation facts registry,
audit markdown consistency, discrepancy transparency, fail-closed validation,
and clean integration into verify_cloud_workers_paper.py without disturbing
references.bib parity or OPSEC invariants.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))


def test_cw5_external_facts_registry_and_audit_doc_verified() -> None:
    import verify_external_facts as vef

    res = vef.verify_external_facts_registry(
        registry_path=REPO_DIR / "external_facts_registry.json",
        audit_md_path=REPO_DIR / "EXTERNAL_FACTS_AUDIT.md",
    )
    assert res["ok"] is True, res["errors"]
    assert res["status"] == "OK"
    assert res["claim_count"] >= 6
    assert res["access_dates"] == ["2026-12-30"]

    by_id = {c["claim_id"]: c for c in res["claims"]}
    assert "gemini4_jan2027_cache_write_125x" in by_id
    assert "gemini_flex_inference_50pct" in by_id
    assert "gemini_batch_api_50pct_24h" in by_id
    assert "gemini_deferred_tier_nov2026" in by_id
    assert "tpu_v5p_specs" in by_id
    assert "tpu_v6e_trillium_specs" in by_id

    # Critical discrepancy: paper says "explicit cache-write fee", whereas official Google docs
    # state Gemini 4 models support implicit caching only with cache_control={"mode": "off"} opt-out.
    c_jan27 = by_id["gemini4_jan2027_cache_write_125x"]
    assert c_jan27["verification_status"] == "PARTIAL_DISCREPANCY"
    assert "implicit" in c_jan27["discrepancy"].lower()
    assert "explicit" in c_jan27["discrepancy"].lower()
    assert "cache_control" in c_jan27["official_fact_summary"]

    # Verified Google docs entries
    assert by_id["gemini_flex_inference_50pct"]["verification_status"] == "VERIFIED"
    assert by_id["gemini_batch_api_50pct_24h"]["verification_status"] == "VERIFIED"
    assert by_id["tpu_v5p_specs"]["verification_status"] == "VERIFIED"
    assert by_id["tpu_v6e_trillium_specs"]["verification_status"] == "VERIFIED"

    # Deferred tier Nov 16, 2026 transparently flagged (not fabricated!)
    c_def = by_id["gemini_deferred_tier_nov2026"]
    assert c_def["verification_status"] == "UNVERIFIED_IN_PUBLIC_AI_STUDIO_DOCS"
    assert len(c_def["discrepancy"]) > 20

    # Audit markdown covers access date, discrepancy, and all claim IDs
    audit_text = (REPO_DIR / "EXTERNAL_FACTS_AUDIT.md").read_text(encoding="utf-8")
    assert "2026-12-30" in audit_text
    assert "implicit caching only" in audit_text.lower()
    assert "cache_control" in audit_text
    assert "explicit cache-write fee" in audit_text.lower()
    for cid in by_id:
        assert cid in audit_text


def test_cw5_negative_validation_fails_closed(tmp_path: Path) -> None:
    import verify_external_facts as vef

    # Variant 1: missing registry fails closed
    r_missing = vef.verify_external_facts_registry(
        registry_path=tmp_path / "missing.json",
        audit_md_path=tmp_path / "missing.md",
    )
    assert r_missing["ok"] is False
    assert r_missing["status"] == "MISSING_FILE"

    # Variant 2: untrusted domain rejected
    bad_domain_reg = {
        "schema_version": "1.0",
        "access_date_utc": "2026-12-30",
        "claims": [
            {
                "claim_id": "fake_claim",
                "topic": "fake",
                "paper_claim": "x",
                "verification_status": "VERIFIED",
                "access_date_utc": "2026-12-30",
                "official_urls": ["https://example.com/not-google-docs"],
                "official_fact_summary": "summary",
                "discrepancy": "",
            }
        ],
    }
    reg_p = tmp_path / "reg.json"
    md_p = tmp_path / "audit.md"
    reg_p.write_text(json.dumps(bad_domain_reg), encoding="utf-8")
    md_p.write_text("# Audit 2026-12-30 fake_claim\n", encoding="utf-8")
    r_dom = vef.verify_external_facts_registry(reg_p, md_p)
    assert r_dom["ok"] is False
    assert r_dom["status"] == "UNTRUSTED_DOMAIN"

    # Variant 3: PARTIAL_DISCREPANCY with empty discrepancy string rejected
    bad_disc_reg = {
        "schema_version": "1.0",
        "access_date_utc": "2026-12-30",
        "claims": [
            {
                "claim_id": "disc_claim",
                "topic": "caching",
                "paper_claim": "x",
                "verification_status": "PARTIAL_DISCREPANCY",
                "access_date_utc": "2026-12-30",
                "official_urls": ["https://aistudio.google.com/docs/caching.md"],
                "official_fact_summary": "summary",
                "discrepancy": "",
            }
        ],
    }
    reg_p.write_text(json.dumps(bad_disc_reg), encoding="utf-8")
    md_p.write_text("# Audit 2026-12-30 disc_claim\n", encoding="utf-8")
    r_disc = vef.verify_external_facts_registry(reg_p, md_p)
    assert r_disc["ok"] is False
    assert r_disc["status"] == "SCHEMA_ERROR"

    # Variant 4: invalid date format rejected
    bad_date_reg = {
        "schema_version": "1.0",
        "access_date_utc": "not-a-date",
        "claims": [
            {
                "claim_id": "date_claim",
                "topic": "pricing",
                "paper_claim": "x",
                "verification_status": "VERIFIED",
                "access_date_utc": "2026/12/30",
                "official_urls": ["https://aistudio.google.com/docs/pricing.md"],
                "official_fact_summary": "summary",
                "discrepancy": "",
            }
        ],
    }
    reg_p.write_text(json.dumps(bad_date_reg), encoding="utf-8")
    md_p.write_text("# Audit 2026-12-30 date_claim\n", encoding="utf-8")
    r_date = vef.verify_external_facts_registry(reg_p, md_p)
    assert r_date["ok"] is False
    assert r_date["status"] == "SCHEMA_ERROR"


def test_cw5_wired_into_verifier_preserving_bibtex_and_opsec() -> None:
    import verify_cloud_workers_paper as vcw

    rc = vcw.main()
    assert rc == 0
    summary = json.loads((REPO_DIR / "verification_summary.json").read_text(encoding="utf-8"))
    assert summary["ok"] is True
    assert summary["bibtex_parity"]["pass"] is True
    assert summary["opsec_scan"]["leak_count"] == 0
    assert "external_facts_audit" in summary
    assert summary["external_facts_audit"]["ok"] is True
    assert summary["external_facts_audit"]["discrepancy_count"] >= 2
