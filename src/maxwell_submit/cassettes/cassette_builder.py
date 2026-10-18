"""Materialize offline golden VCR-style response cassettes for Maxwell Submit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CASSETTES: dict[str, dict[str, Any]] = {
    "braket_default.json": {
        "provider": "braket",
        "job_id": "arn:aws:braket:us-east-1:000000000000:quantum-task/golden-001",
        "status": "COMPLETED",
        "endianness": "big",
        "counts": {"00": 512, "11": 512},
    },
    "azure_default.json": {
        "provider": "azure",
        "job_id": "azure-quantum-golden-001",
        "status": "COMPLETED",
        "endianness": "little",
        "counts": {"00": 512, "11": 512},
    },
    "google_default.json": {
        "provider": "google",
        "job_id": "projects/quantum/processors/willow/jobs/golden-001",
        "status": "COMPLETED",
        "endianness": "big",
        "counts": {"00": 512, "11": 512},
    },
    "ibm_default.json": {
        "provider": "ibm",
        "job_id": "ibm-sampler-v2-golden-001",
        "status": "COMPLETED",
        "endianness": "little",
        "counts": {"00": 512, "11": 512},
    },
    "ibm_rest_default.json": {
        "provider": "ibm_rest",
        "job_id": "ibm-rest-2025-05-01-golden-001",
        "status": "COMPLETED",
        "endianness": "little",
        "counts": {"00": 512, "11": 512},
    },
    "aqt_default.json": {
        "provider": "aqt",
        "job_id": "aqt-arnica-ibex-q1-golden-001",
        "status": "COMPLETED",
        "endianness": "little",
        "counts": {"00": 512, "11": 512},
    },
    "alicebob_default.json": {
        "provider": "alicebob",
        "job_id": "alicebob-felis-boson4-golden-001",
        "status": "COMPLETED",
        "endianness": "big",
        "counts": {"00": 512, "11": 512},
    },
    "cassette_default.json": {
        "provider": "cassette",
        "job_id": "cassette-replay-golden-001",
        "status": "COMPLETED",
        "endianness": "big",
        "counts": {"00": 512, "11": 512},
    },
}


def materialize_cassettes(output_dir: Path | None = None) -> list[Path]:
    """Write all default offline cassette JSON files to disk."""
    target_dir = output_dir or Path(__file__).resolve().parent
    target_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for filename, payload in CASSETTES.items():
        path = target_dir / filename
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written.append(path)
    return written


if __name__ == "__main__":
    paths = materialize_cassettes()
    print(f"Materialized {len(paths)} cassette files.")
