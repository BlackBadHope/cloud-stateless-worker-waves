#!/usr/bin/env python3
"""
External Google Documentation Facts Registry Auditor (CW5).

Validates external_facts_registry.json and EXTERNAL_FACTS_AUDIT.md for:
  - exact schema completeness and ISO-8601 UTC access dates (YYYY-MM-DD)
  - HTTPS URLs restricted strictly to official Google documentation domains
  - mandatory discrepancy disclosure on any PARTIAL_DISCREPANCY or UNVERIFIED entry
  - 1:1 coverage of every registry claim_id in EXTERNAL_FACTS_AUDIT.md
  - zero OPSEC / forbidden patterns
Zero external dependencies (Python 3.12+ stdlib only).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from verify_engine_v3 import FORBIDDEN_PATTERNS, PAPER_DIR

DEFAULT_REGISTRY_PATH = PAPER_DIR / "external_facts_registry.json"
DEFAULT_AUDIT_MD_PATH = PAPER_DIR / "EXTERNAL_FACTS_AUDIT.md"

ALLOWED_OFFICIAL_HOSTS = frozenset({
    "aistudio.google.com",
    "ai.google.dev",
    "docs.cloud.google.com",
    "cloud.google.com",
})

ALLOWED_STATUSES = frozenset({
    "VERIFIED",
    "PARTIAL_DISCREPANCY",
    "UNVERIFIED_IN_PUBLIC_AI_STUDIO_DOCS",
})

ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def verify_external_facts_registry(
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    audit_md_path: Path = DEFAULT_AUDIT_MD_PATH,
) -> dict[str, Any]:
    """Deterministically validate external facts registry and audit markdown."""
    registry_path = Path(registry_path)
    audit_md_path = Path(audit_md_path)

    if not registry_path.is_file() or not audit_md_path.is_file():
        missing = [str(p.name) for p in (registry_path, audit_md_path) if not p.is_file()]
        return {
            "ok": False,
            "status": "MISSING_FILE",
            "errors": [f"Missing required external-facts artifact(s): {', '.join(missing)}"],
            "claim_count": 0,
            "verified_count": 0,
            "discrepancy_count": 0,
            "access_dates": [],
            "claims": [],
            "discrepancies": [],
        }

    reg_raw = registry_path.read_text(encoding="utf-8")
    md_raw = audit_md_path.read_text(encoding="utf-8")

    # OPSEC check on both artifacts
    opsec_errs: list[str] = []
    for name, txt in ((registry_path.name, reg_raw), (audit_md_path.name, md_raw)):
        for pat in FORBIDDEN_PATTERNS:
            if re.search(pat, txt, flags=re.IGNORECASE):
                opsec_errs.append(f"{name}: matched forbidden pattern '{pat}'")
    if opsec_errs:
        return {
            "ok": False,
            "status": "OPSEC_ERROR",
            "errors": opsec_errs,
            "claim_count": 0,
            "verified_count": 0,
            "discrepancy_count": 0,
            "access_dates": [],
            "claims": [],
            "discrepancies": [],
        }

    try:
        reg = json.loads(reg_raw)
    except json.JSONDecodeError as exc:
        return {
            "ok": False,
            "status": "SCHEMA_ERROR",
            "errors": [f"Invalid JSON in {registry_path.name}: {exc}"],
            "claim_count": 0,
            "verified_count": 0,
            "discrepancy_count": 0,
            "access_dates": [],
            "claims": [],
            "discrepancies": [],
        }

    errors: list[str] = []
    domain_errors: list[str] = []

    top_date = reg.get("access_date_utc", "")
    if not isinstance(top_date, str) or not ISO_DATE_RE.match(top_date):
        errors.append(f"Invalid top-level access_date_utc: {top_date!r}")

    claims = reg.get("claims")
    if not isinstance(claims, list) or not claims:
        errors.append("Registry must contain a non-empty 'claims' list")
        claims = []

    req_fields = (
        "claim_id",
        "topic",
        "paper_claim",
        "verification_status",
        "access_date_utc",
        "official_urls",
        "official_fact_summary",
        "discrepancy",
    )
    seen_ids: set[str] = set()
    access_dates: set[str] = set()
    discrepancies: list[dict[str, str]] = []
    verified_count = 0

    for idx, c in enumerate(claims, start=1):
        if not isinstance(c, dict):
            errors.append(f"claim[{idx}]: must be an object")
            continue
        missing_f = [f for f in req_fields if f not in c]
        if missing_f:
            errors.append(f"claim[{idx}]: missing fields {missing_f}")
            continue

        cid = str(c["claim_id"]).strip()
        if not cid or cid in seen_ids:
            errors.append(f"claim[{idx}]: empty or duplicate claim_id {cid!r}")
        seen_ids.add(cid)

        c_date = str(c["access_date_utc"])
        if not ISO_DATE_RE.match(c_date):
            errors.append(f"{cid}: invalid access_date_utc {c_date!r}")
        else:
            access_dates.add(c_date)

        vstatus = str(c["verification_status"])
        if vstatus not in ALLOWED_STATUSES:
            errors.append(f"{cid}: invalid verification_status {vstatus!r}")
        elif vstatus == "VERIFIED":
            verified_count += 1
        else:
            disc_txt = str(c["discrepancy"]).strip()
            if not disc_txt:
                errors.append(f"{cid}: status {vstatus} requires non-empty 'discrepancy' explanation")
            else:
                discrepancies.append({
                    "claim_id": cid,
                    "verification_status": vstatus,
                    "discrepancy": disc_txt,
                })

        urls = c["official_urls"]
        if not isinstance(urls, list) or not urls:
            errors.append(f"{cid}: official_urls must be a non-empty list")
        else:
            for u in urls:
                parsed = urlparse(str(u))
                if parsed.scheme != "https":
                    domain_errors.append(f"{cid}: non-HTTPS URL {u!r}")
                elif parsed.hostname not in ALLOWED_OFFICIAL_HOSTS:
                    domain_errors.append(f"{cid}: untrusted host {parsed.hostname!r} in URL {u!r}")

        if cid and cid not in md_raw:
            errors.append(f"{audit_md_path.name}: missing claim_id '{cid}'")

    if top_date and ISO_DATE_RE.match(top_date) and top_date not in md_raw:
        errors.append(f"{audit_md_path.name}: missing access_date_utc '{top_date}'")

    if domain_errors:
        return {
            "ok": False,
            "status": "UNTRUSTED_DOMAIN",
            "errors": domain_errors + errors,
            "claim_count": len(claims),
            "verified_count": verified_count,
            "discrepancy_count": len(discrepancies),
            "access_dates": sorted(access_dates),
            "claims": claims,
            "discrepancies": discrepancies,
        }

    if errors:
        return {
            "ok": False,
            "status": "SCHEMA_ERROR",
            "errors": errors,
            "claim_count": len(claims),
            "verified_count": verified_count,
            "discrepancy_count": len(discrepancies),
            "access_dates": sorted(access_dates),
            "claims": claims,
            "discrepancies": discrepancies,
        }

    return {
        "ok": True,
        "status": "OK",
        "errors": [],
        "claim_count": len(claims),
        "verified_count": verified_count,
        "discrepancy_count": len(discrepancies),
        "access_dates": sorted(access_dates),
        "claims": claims,
        "discrepancies": discrepancies,
    }


def main() -> int:
    res = verify_external_facts_registry()
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
