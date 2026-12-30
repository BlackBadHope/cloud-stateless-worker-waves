from __future__ import annotations

import os
from abc import ABC, abstractmethod

from .protocol import FactorialCell, RunTelemetry, TaskSpec, Topology


class ModelAdapter(ABC):
    """Clean-room direct public-API adapter contract."""

    replay_only: bool = False

    @abstractmethod
    def execute(self, task: TaskSpec, cell: FactorialCell, seed: int = 0) -> RunTelemetry:
        raise NotImplementedError


class OfficialAPIAdapter(ModelAdapter):
    """Fail-closed adapter stub for official public SDKs (google-genai, openai, anthropic, vllm).

    Future live runner implementations binding a public SDK MUST populate
    ``RunTelemetry.timestamp_utc`` (UTC ISO-8601), ``RunTelemetry.model_version``
    (provider response model identifier), and ``RunTelemetry.provider_request_id``
    (provider HTTP/SDK request identifier) and verify them via
    ``telemetry.require_live_provenance()`` before persisting JSONL logs.
    """

    replay_only = False

    def __init__(self, provider: str, api_key_env: str, model_version: str | None = None):
        self.provider = provider
        self.api_key_env = api_key_env
        self.model_version = model_version

    def execute(self, task: TaskSpec, cell: FactorialCell, seed: int = 0) -> RunTelemetry:
        if not os.environ.get(self.api_key_env):
            raise RuntimeError(f"Live execution requires official {self.provider} API key in env {self.api_key_env}.")
        raise NotImplementedError(f"Bind {self.provider} SDK client in runner for live execution.")


class DeterministicReplayAdapter(ModelAdapter):
    """Offline CI verifier. Strictly marked replay_only=True; cannot emit live benchmark claims."""

    replay_only = True

    def execute(self, task: TaskSpec, cell: FactorialCell, seed: int = 0) -> RunTelemetry:
        is_stateless = cell.topology == Topology.STATELESS_KAHN_DAG
        cached = cell.cache_mode.value == "prefix_cached"
        if is_stateless:
            return RunTelemetry(
                task_id=task.task_id,
                cell_id=cell.cell_id,
                seed=seed,
                uncached_input_tokens=444_000,
                cached_input_tokens=0,
                cache_write_tokens=0,
                output_tokens=18_000,
                peak_ctx_tokens=32_000,
                coordinator_peak_ctx_tokens=38_300,
                wall_ms=120_000.0 + 15_000.0 * task.dag_depth_est,
                passed=(task.dag_depth_est <= 4),
                replay_only=True,
                timestamp_utc=None,
                model_version=cell.model_id,
                provider_request_id=None,
            )
        return RunTelemetry(
            task_id=task.task_id,
            cell_id=cell.cell_id,
            seed=seed,
            uncached_input_tokens=980_000 if cached else 14_560_000,
            cached_input_tokens=13_580_000 if cached else 0,
            cache_write_tokens=300_000 if cached else 0,
            output_tokens=18_000,
            peak_ctx_tokens=346_224,
            coordinator_peak_ctx_tokens=346_224,
            wall_ms=540_000.0,
            passed=True,
            replay_only=True,
            timestamp_utc=None,
            model_version=cell.model_id,
            provider_request_id=None,
        )
