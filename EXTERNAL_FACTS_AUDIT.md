# External Google Documentation Facts Audit

- **Access Date (UTC):** `2026-12-30`
- **Machine-Readable Registry:** `external_facts_registry.json`
- **Deterministic Validator:** `verify_external_facts.py` (wired into `verify_cloud_workers_paper.py`)
- **Manuscript Policy:** No wording in `paper.md`, `main.tex`, `README.md`, or `executive_memo_antigravity_pm.md` was modified unilaterally. Discrepancies discovered during live official-documentation verification are logged transparently below for owner review.

---

## Verified & Flagged Claims Summary

| Claim ID | Status | Access Date | Official Source URL(s) |
| :--- | :--- | :--- | :--- |
| `gemini4_jan2027_cache_write_125x` | `PARTIAL_DISCREPANCY` | `2026-12-30` | `https://aistudio.google.com/docs/caching.md`, `https://aistudio.google.com/docs/pricing.md`, `https://aistudio.google.com/docs/changelog.md` |
| `gemini4_implicit_cache_95pct_read` | `VERIFIED` | `2026-12-30` | `https://aistudio.google.com/docs/caching.md`, `https://aistudio.google.com/docs/pricing.md` |
| `gemini_flex_inference_50pct` | `VERIFIED` | `2026-12-30` | `https://aistudio.google.com/docs/flex-inference.md`, `https://ai.google.dev/gemini-api/docs/flex-inference` |
| `gemini_batch_api_50pct_24h` | `VERIFIED` | `2026-12-30` | `https://aistudio.google.com/docs/batch-api.md`, `https://ai.google.dev/gemini-api/docs/batch-api` |
| `gemini_deferred_tier_nov2026` | `UNVERIFIED_IN_PUBLIC_AI_STUDIO_DOCS` | `2026-12-30` | `https://aistudio.google.com/docs/changelog.md`, `https://aistudio.google.com/llms.txt` |
| `tpu_v5p_specs` | `VERIFIED` | `2026-12-30` | `https://docs.cloud.google.com/tpu/docs/v5p`, `https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm` |
| `tpu_v6e_trillium_specs` | `VERIFIED` | `2026-12-30` | `https://docs.cloud.google.com/tpu/docs/v6e`, `https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm` |

---

## Detailed Live-Verified Findings & Discrepancies

### 1. `gemini4_jan2027_cache_write_125x` (`PARTIAL_DISCREPANCY`)

- **What is verified live (`2026-12-30`):**
  - `https://aistudio.google.com/docs/changelog.md` (December 11, 2026 entry), `https://aistudio.google.com/docs/pricing.md`, and `https://aistudio.google.com/docs/caching.md` confirm that starting **January 12, 2027**, cache writes on all Gemini 4 models cost **`1.25x`** the service tier's base input rate, with a default minimum **5-minute TTL** for the **`95%` read discount (`0.05x`)**.
  - `https://aistudio.google.com/docs/caching.md` explicitly states: *"All Gemini 4 models support implicit caching only."* Explicit `CachedContent` objects apply only to older Gemini 3 / 2.5 `generateContent` endpoints.
  - Callers who do not want to pay `1.25x` for cache writes can opt out per turn via `cache_control={"mode": "off"}` (input-only on the Interactions API; billed at `1.0x` base input while still allowing cached-read lookups for prefixes already in cache).
- **Discrepancy logged for owner review:**
  - `paper.md`, `main.tex`, `README.md`, and `executive_memo_antigravity_pm.md` refer to the January 12, 2027 `c_pre = 1.25x` rate as an **"explicit cache-write fee"**. Because Gemini 4 supports **implicit caching only** with per-turn `cache_control` opt-out, the phrasing "explicit cache-write fee" is imprecise even though the numerical `c_pre = 1.25x` sensitivity analysis (`17.5%-19.6%` savings, `1.0075x` no-arbitrage floor) remains mathematically valid.

### 2. `gemini_deferred_tier_nov2026` (`UNVERIFIED_IN_PUBLIC_AI_STUDIO_DOCS`)

- **What was observed live (`2026-12-30`):**
  - `https://aistudio.google.com/docs/deferred-inference.md` and `https://aistudio.google.com/docs/deferred.md` both returned **HTTP 404**.
  - `https://aistudio.google.com/docs/changelog.md` contained zero entries for `"November 16, 2026"` or `"Deferred tier"`.
  - The upstream `@google/genai` SDK `ServiceTier` enum includes `"deferred"` alongside `"flex" | "standard" | "priority"`, confirming the tier identifier exists in SDK types, but no standalone public AI Studio pricing or GA-date documentation page was found on `2026-12-30`.
- **Discrepancy logged for owner review:**
  - `paper.md`, `main.tex`, and `executive_memo_antigravity_pm.md` cite **"Deferred tier (GA November 16, 2026; 50% discount for background agent turns in Interactions API / ADK)"**. Owner confirmation or an authoritative Vertex AI / Google Cloud citation is needed before keeping the exact GA date in the manuscript.

### 3. Fully Verified Claims (`VERIFIED` on `2026-12-30`)

- **`gemini4_implicit_cache_95pct_read`:** `95%` read discount (`0.05x`), 4,096-token minimum prefix, no separate storage fee on Gemini 4 models (`https://aistudio.google.com/docs/caching.md`, `https://aistudio.google.com/docs/pricing.md`).
- **`gemini_flex_inference_50pct`:** Synchronous `50%` cost reduction with variable latency and best-effort availability (`https://aistudio.google.com/docs/flex-inference.md`, `https://ai.google.dev/gemini-api/docs/flex-inference`).
- **`gemini_batch_api_50pct_24h`:** Asynchronous `50%` cost reduction with 24-hour target turnaround (`https://aistudio.google.com/docs/batch-api.md`, `https://ai.google.dev/gemini-api/docs/batch-api`).
- **`tpu_v5p_specs`:** `95 GiB` HBM, `2,765 GB/s` HBM bandwidth, `459 TFLOPS` BF16 per chip (`https://docs.cloud.google.com/tpu/docs/v5p`).
- **`tpu_v6e_trillium_specs`:** `32 GiB` HBM (`31.25 GiB` usable modeled), `1,638 GB/s` HBM bandwidth, `918 TFLOPS` BF16, `1,836 TOPS` INT8 per chip (`https://docs.cloud.google.com/tpu/docs/v6e`).

---

## Post-Audit Owner-Approved Resolution (`2026-12-30`)

Following owner review of the pre-alignment audit snapshot above (`external_facts_registry.json` preserved as the historical audit record), both discrepancies have been resolved across `paper.md`, `main.tex`, `README.md`, and `executive_memo_antigravity_pm.md`:
1. **`gemini4_jan2027_cache_write_125x`:** Replaced `"explicit cache-write fee"` with `"default 1.25x implicit cache-write rate (with per-turn opt-out via cache_control={'mode': 'off'})"`, keeping all verified `c_pre = 1.25x` numerical results (`17.5%–19.6%` savings, `1.0075x` no-arbitrage floor) unchanged.
2. **`gemini_deferred_tier_nov2026`:** Removed the unverified `"GA November 16, 2026"` date across all four documents, referring instead to verified 50%-discounted Flex inference and Batch APIs alongside SDK `ServiceTier` `"deferred"` support.
