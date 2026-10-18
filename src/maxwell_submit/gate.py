"""7-Point Pre-Flight Safety & Budget Gate (`check_gate`) for maxwell_submit."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from maxwell.registry.loader import ChipRecord, load_chip, normalize_chip_name


class GateCheckError(RuntimeError):
    """Exception raised when any of the 7 pre-flight safety or budget checks fail."""

    def __init__(self, point: int, message: str) -> None:
        self.point = point
        self.message = message
        super().__init__(f"[Gate Check #{point} Failed] {message}")


GateVerificationError = GateCheckError


@dataclass(frozen=True)
class SubmitRequest:
    """Configuration for a quantum execution submission."""

    chip: str
    shots: int = 1000
    mode: str = "local"  # "local" | "cassette" | "dry-run" | "live"
    max_cost_usd: float = 5.00
    max_cost_hqc: float = 50.0
    allow_unverified_topology: bool = False
    allow_post_selection: bool = True
    noise: bool = False
    manifest: dict[str, Any] | str | Path | None = None
    artifact_bytes: bytes | str | Path | None = None


@dataclass(frozen=True)
class CostEstimate:
    """Estimated USD and HQC cost and verified gate payload for a quantum job."""

    estimated_usd: float
    estimated_hqc: float
    duration_minutes: float
    target_chip: str = ""
    computed_sha256: str = ""
    artifact_bytes: bytes = b""
    manifest: dict[str, Any] = field(default_factory=dict)
    passed: bool = True

    @property
    def estimated_cost_usd(self) -> float:
        return self.estimated_usd


GateVerificationResult = CostEstimate


def estimate_job_cost(
    request: SubmitRequest,
    manifest: dict[str, Any],
    chip: ChipRecord,
    *,
    force_hardware_cost: bool = False,
) -> CostEstimate:
    """Compute exact estimated job cost in USD and Quantinuum HQC."""
    req_clean = request.chip.strip().lower().replace("-", "_")
    is_zero_cost_target = (
        (not force_hardware_cost and request.mode in ("local", "cassette", "dry-run", "dry_run"))
        or req_clean.endswith("sc")
        or req_clean.endswith("_e")
        or req_clean in (
            "quantinuum_h2_1e",
            "quantinuum_h2_2e",
            "quantinuum_h1_1e",
            "quantinuum_helios_1e",
        )
    )

    metrics = manifest.get("metrics") or {}
    dur_ns = float(metrics.get("duration_ns", 1000.0))
    total_time_s = (dur_ns * 1e-9 + 0.00025) * request.shots
    duration_minutes = total_time_s / 60.0

    if is_zero_cost_target:
        return CostEstimate(
            estimated_usd=0.0,
            estimated_hqc=0.0,
            duration_minutes=duration_minutes,
            target_chip=chip.name,
            manifest=manifest,
        )

    sub = chip.submit
    cost_usd = (
        sub.per_task_usd
        + request.shots * sub.per_shot_usd
        + duration_minutes * sub.per_minute_usd
    )

    n_1q = int(metrics.get("count_1q_pulse", 0))
    n_2q = int(metrics.get("count_2q", 0))
    n_meas = len(manifest.get("measured_bits") or [])
    hqc = (
        5.0 + (request.shots * (n_1q + 10 * n_2q + 5 * n_meas)) / 5000.0
        if chip.vendor == "quantinuum"
        else 0.0
    )

    return CostEstimate(
        estimated_usd=round(cost_usd, 6),
        estimated_hqc=round(hqc, 6),
        duration_minutes=duration_minutes,
        target_chip=chip.name,
        manifest=manifest,
    )


def check_gate(
    request_or_manifest: SubmitRequest | str | Path | dict[str, Any] | None = None,
    manifest_or_artifact: dict[str, Any] | str | Path | bytes | None = None,
    artifact_bytes: bytes | str | Path | None = None,
    chip: ChipRecord | None = None,
    *,
    record: ChipRecord | None = None,
    manifest_path: str | Path | dict[str, Any] | None = None,
    artifact_path: str | Path | bytes | None = None,
    shots: int = 1000,
    max_cost_usd: float | None = None,
    mode: str = "local",
    live: bool = False,
) -> CostEstimate:
    """Enforce all 7 mandatory pre-flight safety and budget checks before job execution.

    Supports both `(request: SubmitRequest, manifest: dict, artifact_bytes: bytes)`
    and `(manifest_path: Path, artifact_path: Path, shots=..., max_cost_usd=...)`.
    """
    explicit_max_cost = max_cost_usd is not None
    if chip is None and record is not None:
        chip = record

    raw_art: str | Path | bytes | dict[str, Any] | None
    if isinstance(request_or_manifest, SubmitRequest):
        request = request_or_manifest
        m_source = (
            manifest_or_artifact
            if manifest_or_artifact is not None
            else request.manifest
        )
        if isinstance(m_source, (str, Path)):
            manifest = json.loads(Path(m_source).read_text(encoding="utf-8"))
        elif isinstance(m_source, dict):
            manifest = m_source
        else:
            raise ValueError("Manifest dictionary or path is required")
        raw_art = artifact_bytes if artifact_bytes is not None else request.artifact_bytes
    else:
        m_in = manifest_path if manifest_path is not None else request_or_manifest
        a_in = artifact_path if artifact_path is not None else manifest_or_artifact
        if isinstance(m_in, (str, Path)):
            manifest = json.loads(Path(m_in).read_text(encoding="utf-8"))
        elif isinstance(m_in, dict):
            manifest = m_in
        else:
            raise ValueError("Manifest path or dictionary is required")
        raw_art = a_in
        target_c = str(manifest.get("chip") or manifest.get("target_chip") or "ibm_fez")
        eff_mode = "live" if live else mode
        request = SubmitRequest(
            chip=target_c,
            shots=shots,
            mode=eff_mode,
            max_cost_usd=max_cost_usd if max_cost_usd is not None else 5.00,
        )

    if isinstance(raw_art, Path):
        resolved_bytes = raw_art.read_bytes()
    elif isinstance(raw_art, str):
        p_cand = Path(raw_art)
        if "\n" not in raw_art and len(raw_art) < 260 and p_cand.exists():
            resolved_bytes = p_cand.read_bytes()
        else:
            resolved_bytes = raw_art.encode("utf-8")
    elif isinstance(raw_art, bytes):
        resolved_bytes = raw_art
    else:
        raise ValueError("Artifact bytes or path is required")

    if chip is None:
        chip = load_chip(request.chip)

    # Check 1: Hardware lifecycle status check
    if request.mode == "live" and chip.status != "live":
        raise GateCheckError(
            1,
            f"Target chip '{chip.name}' has status='{chip.status}'; only 'live' targets "
            f"are permitted in --mode live.",
        )

    # Check 2: Manifest target chip match
    manifest_chip_raw = str(manifest.get("chip") or manifest.get("target_chip") or "")
    manifest_chip = normalize_chip_name(manifest_chip_raw)
    request_chip = normalize_chip_name(request.chip)
    if manifest_chip != request_chip:
        raise GateCheckError(
            2,
            f"Manifest chip '{manifest_chip_raw}' does not match requested chip '{request.chip}'.",
        )

    # Check 3: Cryptographic SHA-256 artifact integrity check
    actual_sha256 = hashlib.sha256(resolved_bytes).hexdigest()
    expected_sha256 = str(manifest.get("artifact_sha256", ""))
    if actual_sha256 != expected_sha256:
        raise GateCheckError(
            3,
            f"Artifact SHA-256 mismatch: computed {actual_sha256}, "
            f"manifest expected {expected_sha256}.",
        )

    # Check 4: Verified topology check
    if not (chip.topology_verified or request.allow_unverified_topology):
        raise GateCheckError(
            4,
            f"Topology '{chip.topology}' on '{chip.name}' is unverified and "
            f"allow_unverified_topology is False.",
        )

    # Check 5: Hardware shot & gate capacity limits
    metrics = manifest.get("metrics") or {}
    total_gates = int(metrics.get("total_gates", 0))
    if total_gates > chip.submit.max_gates:
        raise GateCheckError(
            5,
            f"Circuit total_gates ({total_gates}) exceeds '{chip.name}' max_gates ({chip.submit.max_gates}).",
        )
    if request.shots <= 0 or request.shots > chip.submit.max_shots:
        raise GateCheckError(
            5,
            f"Requested shots ({request.shots}) outside valid range [1, {chip.submit.max_shots}] "
            f"for '{chip.name}'.",
        )

    # Check 6: Post-selection consent check
    post_select = manifest.get("post_select") or {}
    if post_select and not request.allow_post_selection:
        raise GateCheckError(
            6,
            f"Circuit uses post-selection on classical bits {list(post_select.keys())}, "
            f"but allow_post_selection is False.",
        )

    # Check 7: Budget & Cost Guard (--max-cost-usd and max_cost_hqc)
    cost = estimate_job_cost(
        request,
        manifest,
        chip,
        force_hardware_cost=explicit_max_cost,
    )
    if cost.estimated_usd > request.max_cost_usd + 1e-9:
        raise GateCheckError(
            7,
            f"Estimated job cost ${cost.estimated_usd:.2f} USD exceeds --max-cost-usd "
            f"limit of ${request.max_cost_usd:.2f} USD.",
        )
    if cost.estimated_hqc > request.max_cost_hqc + 1e-9:
        raise GateCheckError(
            7,
            f"Estimated Quantinuum HQC cost {cost.estimated_hqc:.2f} exceeds max_cost_hqc "
            f"limit of {request.max_cost_hqc:.2f}.",
        )

    return CostEstimate(
        estimated_usd=cost.estimated_usd,
        estimated_hqc=cost.estimated_hqc,
        duration_minutes=cost.duration_minutes,
        target_chip=chip.name,
        computed_sha256=actual_sha256,
        artifact_bytes=resolved_bytes,
        manifest=manifest,
        passed=True,
    )
