from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class Topology(str, Enum):
    STATEFUL = "stateful"
    STATELESS_KAHN_DAG = "stateless_kahn_dag"


class Packaging(str, Enum):
    RAW_SELF_DISCOVERY = "raw_self_discovery"
    STAGE0_SNAPSHOT = "stage0_snapshot"


class CacheMode(str, Enum):
    UNCACHED = "uncached"
    PREFIX_CACHED = "prefix_cached"


class TaskStratum(str, Enum):
    MULTI_FILE_LOCALIZATION = "multi_file_localization"
    SECURITY_INVARIANT_AUDIT = "security_invariant_audit"
    COUPLED_MULTI_HOP_REFACTOR = "coupled_multi_hop_refactor"  # Stateful-favored control


@dataclass(frozen=True)
class FactorialCell:
    topology: Topology
    packaging: Packaging
    cache_mode: CacheMode
    model_id: str

    @property
    def cell_id(self) -> str:
        return f"{self.topology.value}__{self.packaging.value}__{self.cache_mode.value}__{self.model_id}"


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    stratum: TaskStratum
    dag_depth_est: int
    repo_files: int
    oracle_cmd: str
    description: str


def _is_valid_utc_iso8601(value: str) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    raw = value.strip()
    if not (raw.endswith("Z") or raw.endswith("+00:00")):
        return False
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return False
    return dt.tzinfo is not None and dt.utcoffset() is not None and dt.utcoffset().total_seconds() == 0


@dataclass
class RunTelemetry:
    task_id: str
    cell_id: str
    seed: int
    uncached_input_tokens: int
    cached_input_tokens: int
    cache_write_tokens: int
    output_tokens: int
    peak_ctx_tokens: int
    coordinator_peak_ctx_tokens: int
    wall_ms: float
    passed: bool
    replay_only: bool = False
    error: str | None = None
    # Provenance fields for future live runs (kept None in offline replay; never fabricated)
    timestamp_utc: str | None = None
    model_version: str | None = None
    provider_request_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def effective_billing_tokens(self, alpha: float = 0.10, beta: float = 1.25) -> float:
        return self.uncached_input_tokens + alpha * self.cached_input_tokens + beta * self.cache_write_tokens

    def require_live_provenance(self) -> None:
        """Fail-closed provenance check for future live API runs (replay_only=False).

        Requires a valid UTC ISO-8601 timestamp_utc, non-empty model_version, and
        non-empty provider_request_id. Offline replay_only=True records are exempt.
        """
        if self.replay_only:
            return
        missing: list[str] = []
        if not self.timestamp_utc or not _is_valid_utc_iso8601(self.timestamp_utc):
            missing.append("timestamp_utc (must be UTC ISO-8601, e.g. 2026-12-08T04:36:52Z)")
        if not isinstance(self.model_version, str) or not self.model_version.strip():
            missing.append("model_version")
        if not isinstance(self.provider_request_id, str) or not self.provider_request_id.strip():
            missing.append("provider_request_id")
        if missing:
            raise ValueError(
                "Live RunTelemetry (replay_only=False) missing required provenance fields: "
                + ", ".join(missing)
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_factorial_matrix(models: tuple[str, str] = ("frontier-a", "frontier-b")) -> list[FactorialCell]:
    return [
        FactorialCell(t, p, c, m)
        for t in Topology
        for p in Packaging
        for c in CacheMode
        for m in models
    ]
