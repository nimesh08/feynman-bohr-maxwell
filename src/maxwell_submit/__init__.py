"""Maxwell Submit: Verified cloud execution and simulation package for Maxwell ISA."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from maxwell.ir import MaxwellProgram
from maxwell_submit.adapters import (
    ADAPTER_REGISTRY,
    BaseVerbatimAdapter,
    SubmissionReceipt,
    get_adapter,
)
from maxwell_submit.credentials import ApiKey, resolve_api_key, resolve_credentials
from maxwell_submit.gate import (
    CostEstimate,
    GateCheckError,
    GateVerificationError,
    GateVerificationResult,
    SubmitRequest,
    check_gate,
    estimate_job_cost,
)
from maxwell_submit.histogram import (
    CanonicalHistogram,
    ExecutionResult,
    canonicalize_counts,
    canonicalize_histogram,
    canonicalize_probabilities,
)
from maxwell_submit.simulator import SimulationResult, simulate_maxwell_program

__all__ = [
    "ADAPTER_REGISTRY",
    "ApiKey",
    "BaseVerbatimAdapter",
    "CanonicalHistogram",
    "CostEstimate",
    "ExecutionResult",
    "GateCheckError",
    "GateVerificationError",
    "GateVerificationResult",
    "SimulationResult",
    "SubmissionReceipt",
    "SubmitRequest",
    "canonicalize_counts",
    "canonicalize_histogram",
    "canonicalize_probabilities",
    "check_gate",
    "estimate_job_cost",
    "get_adapter",
    "resolve_api_key",
    "resolve_credentials",
    "simulate_maxwell_program",
    "submit_artifact",
]


def submit_artifact(
    manifest_path: str | Path | dict[str, Any],
    artifact_path: str | Path | bytes,
    provider: str = "local",
    shots: int = 1024,
    max_cost_usd: float | None = None,
    noisy: bool = False,
    seed: int = 42,
    program: MaxwellProgram | None = None,
    api_key: ApiKey | str | None = None,
    live: bool = False,
    braket_device: str | None = None,
    wait_timeout_seconds: float = 60.0,
) -> SubmissionReceipt:
    """Verify the 7-point gate and submit the compiled artifact to the chosen provider."""
    gate_result = check_gate(
        manifest_path=manifest_path,
        artifact_path=artifact_path,
        shots=shots,
        max_cost_usd=max_cost_usd,
        live=live,
    )
    adapter = get_adapter(
        provider,
        noisy=noisy,
        seed=seed,
        braket_device=braket_device,
        wait_timeout_seconds=wait_timeout_seconds,
    )
    wrapped_key = ApiKey(api_key) if isinstance(api_key, str) else api_key
    return adapter.submit(
        gate_result=gate_result,
        shots=shots,
        api_key=wrapped_key,
        program=program,
        live=live,
    )

