"""Maxwell compilation manifest (.manifest.json) builder and validator."""

from __future__ import annotations

import hashlib
from typing import Any

from maxwell.ir import MaxwellProgram
from maxwell.registry.loader import ChipRecord, load_chip
from maxwell.verify.metrics import PhysicalMetrics, compute_physical_metrics


def build_manifest(
    program: MaxwellProgram,
    artifact_text: str | bytes,
    dialect: str,
    chip: ChipRecord | None = None,
    metrics: PhysicalMetrics | None = None,
    routed_swaps: int | None = None,
    fused_swaps: int = 0,
    virtual_z_count: int = 0,
    shots: int = 1000,
) -> dict[str, Any]:
    """Construct a schema_version: 2 compilation manifest for maxwell_submit."""
    if chip is None:
        chip = load_chip(program.chip)
    resolved_swaps = routed_swaps if routed_swaps is not None else program.routed_swaps
    if metrics is None:
        metrics = compute_physical_metrics(
            program,
            chip=chip,
            routed_swaps=resolved_swaps,
            fused_swaps=fused_swaps,
            virtual_z_count=virtual_z_count,
        )

    raw_bytes = (
        artifact_text.encode("utf-8") if isinstance(artifact_text, str) else artifact_text
    )
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()

    phys_to_log: dict[int, int] = {
        p: l_idx for l_idx, p in enumerate(program.final_layout)
    }
    relabel: dict[str, int] = {
        str(l_idx): int(p) for l_idx, p in enumerate(program.final_layout)
    }

    measured_bits: list[dict[str, int]] = []
    post_select: dict[str, int] = {str(k): int(v) for k, v in program.post_select.items()}
    for inst in program.instructions:
        if inst.gate == "measure" and inst.qubits:
            p_q = inst.qubits[0]
            b_idx = inst.clbits[0] if inst.clbits else 0
            l_q = phys_to_log.get(p_q, 0)
            measured_bits.append(
                {
                    "clbit": int(b_idx),
                    "physical_qubit": int(p_q),
                    "logical_qubit": int(l_q),
                }
            )
            if "post_select" in inst.metadata:
                post_select[str(b_idx)] = int(inst.metadata["post_select"])

    total_gates = metrics.count_1q_pulse + metrics.count_virtual_z + metrics.count_2q
    est_cost_usd = float(chip.submit.per_task_usd + shots * chip.submit.per_shot_usd)

    return {
        "schema_version": 2,
        "schema": "fbm.manifest/v2",
        "program_name": program.name,
        "chip": chip.name,
        "target_chip": chip.name,
        "vendor": chip.vendor,
        "modality": chip.modality,
        "dialect": dialect,
        "artifact_sha256": sha256_hex,
        "num_qubits": int(program.num_qubits),
        "logical_qubits": int(program.num_qubits),
        "num_clbits": int(program.num_clbits),
        "index_base": int(chip.index_base),
        "initial_layout": [int(p) for p in program.initial_layout],
        "final_layout": [int(p) for p in program.final_layout],
        "relabel": relabel,
        "measured_bits": measured_bits,
        "post_select": post_select,
        "estimated_cost_usd": round(est_cost_usd, 6),
        "estimated_fidelity": float(metrics.estimated_fidelity),
        "metrics": {
            "total_gates": int(total_gates),
            "count_1q_pulse": int(metrics.count_1q_pulse),
            "count_virtual_z": int(metrics.count_virtual_z),
            "count_2q": int(metrics.count_2q),
            "two_q_breakdown": dict(metrics.two_q_breakdown),
            "routed_swaps": int(metrics.routed_swaps),
            "fused_swaps": int(metrics.fused_swaps),
            "depth": int(metrics.depth),
            "two_q_depth": int(metrics.two_q_depth),
            "duration_ns": float(metrics.duration_ns),
            "estimated_fidelity": float(metrics.estimated_fidelity),
        },
    }


def validate_manifest(manifest: dict[str, Any]) -> None:
    """Validate a manifest dictionary against the schema_version: 2 manifest contract."""
    if not isinstance(manifest, dict):
        raise ValueError("Manifest must be a JSON object")
    required = {
        "schema_version",
        "chip",
        "dialect",
        "artifact_sha256",
        "num_qubits",
        "num_clbits",
        "initial_layout",
        "final_layout",
        "relabel",
        "measured_bits",
        "post_select",
        "metrics",
    }
    missing = required - set(manifest.keys())
    if missing:
        raise ValueError(f"Manifest missing required keys: {sorted(missing)}")
    if manifest["schema_version"] != 2:
        raise ValueError(f"Unsupported manifest schema_version: {manifest['schema_version']}")
    sha = manifest["artifact_sha256"]
    if not isinstance(sha, str) or len(sha) != 64:
        raise ValueError("artifact_sha256 must be a 64-character hex SHA-256 string")
