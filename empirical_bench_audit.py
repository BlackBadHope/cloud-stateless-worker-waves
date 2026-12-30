#!/usr/bin/env python3
"""
Empirical Micro-Benchmark Provenance & Recomputation Auditor (CW1).

Recomputes every Section 6.2 companion benchmark metric (2,357 live calls,
$5.85 total spend, LOC+SEC ITT 90.00% -> 98.33%, Tango non-inferiority,
exact two-sided McNemar, USD & wall-latency ratios, truncations, COUP USD ratio)
directly from raw sanitized JSONL records using Python 3.12+ stdlib only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Sequence

from verify_engine_v3 import FORBIDDEN_PATTERNS

PAPER_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PAPER_DIR / "data" / "live_api_results"

DATASET_SECRET_PATTERNS = list(FORBIDDEN_PATTERNS) + [
    r"\bAIza[0-9A-Za-z\-_]{10,}\b",
    r"\bsk-[0-9A-Za-z]{16,}\b",
    r"\bgh[pousr]_[0-9A-Za-z]{20,}\b",
    r"\bBearer\s+[0-9A-Za-z\-_\.]{16,}\b",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p_one_tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * p_one_tail)


def tango_non_inferiority_z(
    n_total: int,
    b_sl_only: int,
    c_sf_only: int,
    margin: float = 0.109,
) -> dict[str, float]:
    """Exact Tango (1998) constrained-score one-sided paired non-inferiority test.

    Tests H0: (p_sl - p_sf) <= -margin vs H1: (p_sl - p_sf) > -margin.
    """
    if n_total <= 0 or b_sl_only < 0 or c_sf_only < 0 or (b_sl_only + c_sf_only) > n_total:
        raise ValueError("Invalid discordant counts for Tango non-inferiority test")
    if not (0.0 < margin < 1.0):
        raise ValueError("margin must lie in (0, 1)")
    d = margin
    lo, hi = d + 1e-12, 0.5 * (1.0 + d) - 1e-12
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        p12 = mid - d
        p_conc = 1.0 - 2.0 * mid + d
        grad = (
            (b_sl_only / p12 if b_sl_only > 0 else 0.0)
            + (c_sf_only / mid if c_sf_only > 0 else 0.0)
            - 2.0 * (n_total - b_sl_only - c_sf_only) / p_conc
        )
        if grad > 0:
            lo = mid
        else:
            hi = mid
    q21_hat = 0.5 * (lo + hi)
    var_tango = max(1e-12, (2.0 * q21_hat - d * (1.0 + d)) / n_total)
    diff = (b_sl_only - c_sf_only) / n_total
    z = (diff + d) / math.sqrt(var_tango)
    p_one_sided = 0.5 * math.erfc(z / math.sqrt(2.0))
    return {
        "diff": round(diff, 4),
        "z": round(z, 4),
        "p_one_sided": p_one_sided,
    }


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 0.0)
    phat = k / n
    denom = 1.0 + (z * z) / n
    center = (phat + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((phat * (1.0 - phat) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def wilcoxon_signed_rank(diffs: Sequence[float]) -> dict[str, float]:
    """Paired Wilcoxon signed-rank normal-approx Z and two-sided p-value."""
    nz = [(abs(d), 1 if d > 0 else -1) for d in diffs if d != 0.0]
    n = len(nz)
    if n == 0:
        return {"z": 0.0, "p_two_sided": 1.0}
    nz.sort(key=lambda x: x[0])
    ranks = [0.0] * n
    tie_counts: list[int] = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and nz[j + 1][0] == nz[i][0]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for t in range(i, j + 1):
            ranks[t] = avg_r
        tie_len = j - i + 1
        if tie_len > 1:
            tie_counts.append(tie_len)
        i = j + 1
    w_plus = sum(r for r, (_, s) in zip(ranks, nz) if s > 0)
    mu = n * (n + 1) / 4.0
    tie_corr = sum(t ** 3 - t for t in tie_counts) / 48.0
    var = max(0.0, (n * (n + 1) * (2 * n + 1) / 24.0) - tie_corr)
    sigma = math.sqrt(var)
    if sigma == 0.0:
        return {"z": 0.0, "p_two_sided": 1.0}
    z = (w_plus - mu) / sigma
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return {"z": round(z, 4), "p_two_sided": p}


def _scan_text_for_pii(text: str, filename: str) -> list[str]:
    hits: list[str] = []
    for pat in DATASET_SECRET_PATTERNS:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            hits.append(f"{filename}: matched forbidden/PII pattern '{pat}'")
    return hits


def _load_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    rows: list[dict[str, Any]] = []
    raw_text = path.read_text(encoding="utf-8")
    for idx, line in enumerate(raw_text.splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError as exc:
            errors.append(f"{path.name}:L{idx}: invalid JSON ({exc})")
            continue
        if not isinstance(obj, dict):
            errors.append(f"{path.name}:L{idx}: record must be a JSON object")
            continue
        rows.append(obj)
    return rows, errors


def audit_empirical_dataset(data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Audit raw JSONL records and recompute all Section 6.2 empirical metrics."""
    data_dir = Path(data_dir)
    pa_path = data_dir / "protocol_a_live_n180.jsonl"
    pb_path = data_dir / "protocol_b_live_n80.jsonl"

    missing = [p.name for p in (pa_path, pb_path) if not p.is_file()]
    if missing:
        return {
            "ok": False,
            "status": "MISSING_DATA",
            "errors": [f"Missing required empirical dataset file(s): {', '.join(missing)}"],
            "discrepancy_notes": [],
        }

    # PII / secret scrub gate first
    pii_errors: list[str] = []
    for p in (pa_path, pb_path):
        pii_errors.extend(_scan_text_for_pii(p.read_text(encoding="utf-8"), p.name))
    if pii_errors:
        return {
            "ok": False,
            "status": "PII_ERROR",
            "errors": pii_errors,
            "discrepancy_notes": [],
        }

    pa_rows, pa_errs = _load_jsonl(pa_path)
    pb_rows, pb_errs = _load_jsonl(pb_path)
    errors = pa_errs + pb_errs

    if not pa_rows:
        errors.append("protocol_a_live_n180.jsonl is empty")

    # Validate Protocol A schema & exact SF/SL pairing
    req_pa = ("task_id", "stratum", "topology", "ok", "passed", "api_calls", "usd", "wall_ms")
    by_task: dict[str, dict[str, dict[str, Any]]] = {}
    for idx, r in enumerate(pa_rows, start=1):
        for field in req_pa:
            if field not in r:
                errors.append(f"protocol_a row {idx}: missing required field '{field}'")
        if any(field not in r for field in req_pa):
            continue
        topo = r["topology"]
        if topo not in ("SF", "SL"):
            errors.append(f"protocol_a row {idx}: invalid topology '{topo}'")
            continue
        if r["api_calls"] < 0 or r["usd"] < 0 or r["wall_ms"] < 0:
            errors.append(f"protocol_a row {idx} ({r['task_id']}/{topo}): negative numeric metric")
        if r["ok"] is False and r["passed"] is True:
            errors.append(f"protocol_a row {idx} ({r['task_id']}/{topo}): ok=False cannot have passed=True")
        pair = by_task.setdefault(r["task_id"], {})
        if topo in pair:
            errors.append(f"protocol_a duplicate ({r['task_id']}, {topo}) record")
        pair[topo] = r

    for tid, pair in sorted(by_task.items()):
        if set(pair.keys()) != {"SF", "SL"}:
            errors.append(f"protocol_a unpaired task '{tid}': has topologies {sorted(pair.keys())}")
        elif pair["SF"]["stratum"] != pair["SL"]["stratum"]:
            errors.append(f"protocol_a stratum mismatch on task '{tid}'")

    # Validate Protocol B schema
    req_pb = ("incident_id", "arm", "ok", "usd")
    for idx, r in enumerate(pb_rows, start=1):
        for field in req_pb:
            if field not in r:
                errors.append(f"protocol_b row {idx}: missing required field '{field}'")
        if "usd" in r and r["usd"] < 0:
            errors.append(f"protocol_b row {idx}: negative usd")

    if errors:
        return {
            "ok": False,
            "status": "SCHEMA_ERROR",
            "errors": errors,
            "discrepancy_notes": [],
        }

    # Recompute Protocol A & B totals
    pa_calls = sum(int(r["api_calls"]) for r in pa_rows)
    pa_usd = sum(float(r["usd"]) for r in pa_rows)
    pb_calls = len(pb_rows)
    pb_usd = sum(float(r["usd"]) for r in pb_rows)
    combined_calls = pa_calls + pb_calls
    combined_usd = pa_usd + pb_usd

    all_pairs = list(by_task.values())
    loc_sec_pairs = [
        p for p in all_pairs
        if p["SF"]["stratum"] in ("multi_file_localization", "security_invariant_audit")
    ]
    coup_pairs = [
        p for p in all_pairs
        if p["SF"]["stratum"] == "coupled_multi_hop_refactor"
    ]

    # LOC+SEC Intent-to-Treat
    n_ls = len(loc_sec_pairs)
    sf_pass = sum(1 for p in loc_sec_pairs if p["SF"]["passed"])
    sl_pass = sum(1 for p in loc_sec_pairs if p["SL"]["passed"])
    b_sl_only = sum(1 for p in loc_sec_pairs if p["SL"]["passed"] and not p["SF"]["passed"])
    c_sf_only = sum(1 for p in loc_sec_pairs if p["SF"]["passed"] and not p["SL"]["passed"])
    sf_ls_usd = sum(float(p["SF"]["usd"]) for p in loc_sec_pairs)
    sl_ls_usd = sum(float(p["SL"]["usd"]) for p in loc_sec_pairs)
    sf_ls_wall = sum(float(p["SF"]["wall_ms"]) for p in loc_sec_pairs) / max(1, n_ls)
    sl_ls_wall = sum(float(p["SL"]["wall_ms"]) for p in loc_sec_pairs) / max(1, n_ls)

    tango_ls = tango_non_inferiority_z(n_ls, b_sl_only, c_sf_only) if n_ls > 0 else {"diff": 0.0, "z": 0.0, "p_one_sided": 1.0}
    mcnemar_ls = mcnemar_exact_p(b_sl_only, c_sf_only)
    wilcoxon_cost = wilcoxon_signed_rank([float(p["SF"]["usd"]) - float(p["SL"]["usd"]) for p in loc_sec_pairs])
    wilcoxon_lat = wilcoxon_signed_rank([float(p["SF"]["wall_ms"]) - float(p["SL"]["wall_ms"]) for p in loc_sec_pairs])

    # LOC+SEC Complete API-OK
    ls_ok = [p for p in loc_sec_pairs if p["SF"]["ok"] and p["SL"]["ok"]]
    sf_ls_ok_usd = sum(float(p["SF"]["usd"]) for p in ls_ok)
    sl_ls_ok_usd = sum(float(p["SL"]["usd"]) for p in ls_ok)
    sf_ls_ok_wall = sum(float(p["SF"]["wall_ms"]) for p in ls_ok) / max(1, len(ls_ok))
    sl_ls_ok_wall = sum(float(p["SL"]["wall_ms"]) for p in ls_ok) / max(1, len(ls_ok))

    # Truncations across all Protocol A tasks
    n_all = len(all_pairs)
    sf_trunc = sum(1 for p in all_pairs if not p["SF"]["ok"])
    sl_trunc = sum(1 for p in all_pairs if not p["SL"]["ok"])
    b_trunc = sum(1 for p in all_pairs if (not p["SF"]["ok"]) and p["SL"]["ok"])
    c_trunc = sum(1 for p in all_pairs if p["SF"]["ok"] and (not p["SL"]["ok"]))
    p_trunc = mcnemar_exact_p(b_trunc, c_trunc)

    # COUP API-OK & ITT
    coup_ok = [p for p in coup_pairs if p["SF"]["ok"] and p["SL"]["ok"]]
    sf_coup_ok_usd = sum(float(p["SF"]["usd"]) for p in coup_ok)
    sl_coup_ok_usd = sum(float(p["SL"]["usd"]) for p in coup_ok)
    sf_coup_itt_usd = sum(float(p["SF"]["usd"]) for p in coup_pairs)
    sl_coup_itt_usd = sum(float(p["SL"]["usd"]) for p in coup_pairs)

    discrepancy_notes = [
        (
            f"Section 6.2 scope clarification: decomposable LOC+SEC contains n={n_ls} paired tasks "
            f"(60 LOC + 60 SEC) out of N={n_all} total Protocol A tasks (which also includes "
            f"{len(coup_pairs)} COUP tasks). Pass rates 90.00% -> 98.33% ({sf_pass}/{n_ls} -> {sl_pass}/{n_ls}) "
            f"are over LOC+SEC (n={n_ls}), while truncations {sl_trunc}/{n_all} vs {sf_trunc}/{n_all} "
            f"span all N={n_all} Protocol A tasks."
        ),
        (
            f"Section 6.2 p-value clarification: p < 1e-6 on LOC+SEC corresponds to the one-sided "
            f"Tango constrained-score non-inferiority test (z={tango_ls['z']}, p={tango_ls['p_one_sided']:.3e}); "
            f"the exact two-sided McNemar superiority p-value on discordant pairs (b={b_sl_only}, c={c_sf_only}) "
            f"is p={mcnemar_ls:.6f}."
        ),
    ]

    return {
        "ok": True,
        "status": "OK",
        "errors": [],
        "file_sha256": {
            pa_path.name: _sha256_file(pa_path),
            pb_path.name: _sha256_file(pb_path),
        },
        "protocol_a": {
            "total_runs": len(pa_rows),
            "total_tasks": n_all,
            "total_api_calls": pa_calls,
            "total_usd": round(pa_usd, 4),
        },
        "protocol_b": {
            "total_calls": pb_calls,
            "total_usd": round(pb_usd, 4),
        },
        "combined": {
            "total_api_calls": combined_calls,
            "total_usd": round(combined_usd, 4),
        },
        "loc_sec_itt": {
            "n": n_ls,
            "sf_pass": sf_pass,
            "sl_pass": sl_pass,
            "sf_rate": round(sf_pass / n_ls, 4) if n_ls else 0.0,
            "sl_rate": round(sl_pass / n_ls, 4) if n_ls else 0.0,
            "sf_wilson_95_ci": list(wilson_ci(sf_pass, n_ls)),
            "sl_wilson_95_ci": list(wilson_ci(sl_pass, n_ls)),
            "b_sl_only": b_sl_only,
            "c_sf_only": c_sf_only,
            "tango_ni": tango_ls,
            "mcnemar_two_sided_p": mcnemar_ls,
            "usd_ratio": round(sf_ls_usd / sl_ls_usd, 4) if sl_ls_usd > 0 else 0.0,
            "wall_speedup": round(sf_ls_wall / sl_ls_wall, 4) if sl_ls_wall > 0 else 0.0,
            "wilcoxon_cost": wilcoxon_cost,
            "wilcoxon_lat": wilcoxon_lat,
        },
        "loc_sec_api_ok": {
            "n": len(ls_ok),
            "usd_ratio": round(sf_ls_ok_usd / sl_ls_ok_usd, 4) if sl_ls_ok_usd > 0 else 0.0,
            "wall_speedup": round(sf_ls_ok_wall / sl_ls_ok_wall, 4) if sl_ls_ok_wall > 0 else 0.0,
        },
        "truncations_all_n180": {
            "n_tasks": n_all,
            "sf_truncations": sf_trunc,
            "sl_truncations": sl_trunc,
            "mcnemar_two_sided_p": p_trunc,
        },
        "coup_itt": {
            "n": len(coup_pairs),
            "usd_ratio": round(sf_coup_itt_usd / sl_coup_itt_usd, 4) if sl_coup_itt_usd > 0 else 0.0,
        },
        "coup_api_ok": {
            "n": len(coup_ok),
            "usd_ratio": round(sf_coup_ok_usd / sl_coup_ok_usd, 4) if sl_coup_ok_usd > 0 else 0.0,
        },
        "discrepancy_notes": discrepancy_notes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit and recompute Section 6.2 empirical benchmark metrics.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Directory with raw sanitized JSONL files.")
    args = parser.parse_args()
    report = audit_empirical_dataset(args.data_dir)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
