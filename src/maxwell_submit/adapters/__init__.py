"""Cloud provider adapters for Maxwell Submit enforcing Verbatim Artifact Transmission."""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from maxwell.ir import MaxwellProgram
from maxwell_submit.credentials import ApiKey, resolve_api_key
from maxwell_submit.gate import GateVerificationResult
from maxwell_submit.histogram import (
    CanonicalHistogram,
    canonicalize_counts,
    canonicalize_probabilities,
)
from maxwell_submit.simulator import simulate_maxwell_program


@dataclass(frozen=True)
class SubmissionReceipt:
    """Result receipt from a local, cassette, or cloud QPU execution."""

    provider: str
    target_chip: str
    job_id: str
    status: str
    shots: int
    artifact_sha256: str
    transmitted_payload: dict[str, Any]
    histogram: CanonicalHistogram
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "target_chip": self.target_chip,
            "job_id": self.job_id,
            "status": self.status,
            "shots": self.shots,
            "artifact_sha256": self.artifact_sha256,
            "transmitted_payload": self.transmitted_payload,
            "histogram": self.histogram.to_dict(),
            "metadata": self.metadata,
        }


class CloudAdapter(Protocol):
    """Protocol for all Maxwell cloud execution adapters."""

    provider_name: str

    def build_payload(
        self,
        gate_result: GateVerificationResult,
        shots: int,
    ) -> dict[str, Any]:
        """Build the provider request payload containing verbatim artifact text."""
        ...

    def submit(
        self,
        gate_result: GateVerificationResult,
        shots: int = 1024,
        api_key: ApiKey | None = None,
        program: MaxwellProgram | None = None,
        cassette_dir: Path | None = None,
        live: bool = False,
    ) -> SubmissionReceipt:
        """Transmit the verified artifact and return a canonicalized receipt."""
        ...


class BaseVerbatimAdapter:
    """Base adapter that enforces verbatim transmission of the compiled artifact."""

    provider_name: str = "base"

    def _verbatim_source(self, gate_result: GateVerificationResult) -> str:
        return gate_result.artifact_bytes.decode("utf-8")

    def build_payload(
        self,
        gate_result: GateVerificationResult,
        shots: int,
    ) -> dict[str, Any]:
        source_text = self._verbatim_source(gate_result)
        return {
            "provider": self.provider_name,
            "target_chip": gate_result.target_chip,
            "dialect": gate_result.manifest.get("dialect", "openqasm3"),
            "shots": shots,
            "artifact_sha256": gate_result.computed_sha256,
            "verbatim_program": source_text,
        }

    def submit(
        self,
        gate_result: GateVerificationResult,
        shots: int = 1024,
        api_key: ApiKey | None = None,
        program: MaxwellProgram | None = None,
        cassette_dir: Path | None = None,
        live: bool = False,
    ) -> SubmissionReceipt:
        payload = self.build_payload(gate_result, shots)
        if not live:
            return _replay_or_simulate(
                provider=self.provider_name,
                payload=payload,
                gate_result=gate_result,
                shots=shots,
                program=program,
                cassette_dir=cassette_dir,
            )
        resolved_key = api_key or resolve_api_key(self.provider_name, required=True)
        return self._submit_live(payload, gate_result, shots, resolved_key)

    def _submit_live(
        self,
        payload: dict[str, Any],
        gate_result: GateVerificationResult,
        shots: int,
        api_key: ApiKey | None,
    ) -> SubmissionReceipt:
        raise NotImplementedError(
            f"Live cloud submission for '{self.provider_name}' requires network endpoint access."
        )


class LocalSimulatorAdapter(BaseVerbatimAdapter):
    """Exact statevector and hardware-calibrated noise model simulator adapter."""

    provider_name = "local"

    def __init__(self, noisy: bool = False, seed: int = 42) -> None:
        self.noisy = noisy
        self.seed = seed

    def submit(
        self,
        gate_result: GateVerificationResult,
        shots: int = 1024,
        api_key: ApiKey | None = None,
        program: MaxwellProgram | None = None,
        cassette_dir: Path | None = None,
        live: bool = False,
    ) -> SubmissionReceipt:
        payload = self.build_payload(gate_result, shots)
        if program is None:
            raise ValueError("LocalSimulatorAdapter requires a MaxwellProgram instance.")
        sim = simulate_maxwell_program(
            program,
            shots=shots,
            noisy=self.noisy,
            seed=self.seed,
        )
        return SubmissionReceipt(
            provider="local",
            target_chip=gate_result.target_chip,
            job_id=f"local-sim-{gate_result.computed_sha256[:12]}",
            status="COMPLETED",
            shots=shots,
            artifact_sha256=gate_result.computed_sha256,
            transmitted_payload=payload,
            histogram=sim.histogram,
            metadata={
                "noisy": self.noisy,
                "exact_probabilities": sim.exact_probabilities,
            },
        )


class CassetteAdapter(BaseVerbatimAdapter):
    """Offline VCR-style cassette replay adapter for deterministic CI testing."""

    provider_name = "cassette"

    def submit(
        self,
        gate_result: GateVerificationResult,
        shots: int = 1024,
        api_key: ApiKey | None = None,
        program: MaxwellProgram | None = None,
        cassette_dir: Path | None = None,
        live: bool = False,
    ) -> SubmissionReceipt:
        payload = self.build_payload(gate_result, shots)
        return _replay_or_simulate(
            provider="cassette",
            payload=payload,
            gate_result=gate_result,
            shots=shots,
            program=program,
            cassette_dir=cassette_dir,
        )


class BraketAdapter(BaseVerbatimAdapter):
    """Amazon Braket verbatim OpenQASM 3.0 / Analog Hamiltonian Simulation adapter."""

    provider_name = "braket"

    def build_payload(
        self,
        gate_result: GateVerificationResult,
        shots: int,
    ) -> dict[str, Any]:
        source_text = self._verbatim_source(gate_result)
        dialect = gate_result.manifest.get("dialect", "braket_oq3")
        if dialect == "quera_ahs":
            action = {
                "type": "braket.ir.ahs.program",
                "program": json.loads(source_text),
            }
        else:
            action = {
                "type": "braket.ir.openqasm.program",
                "source": source_text,
                "inputs": {},
            }
        return {
            "provider": "braket",
            "deviceArn": f"arn:aws:braket:::device/qpu/{gate_result.target_chip}",
            "shots": shots,
            "artifact_sha256": gate_result.computed_sha256,
            "action": action,
        }


class AzureQuantumAdapter(BaseVerbatimAdapter):
    """Azure Quantum verbatim QIR / IonQ JSON / Pasqal Pulser adapter."""

    provider_name = "azure"

    def build_payload(
        self,
        gate_result: GateVerificationResult,
        shots: int,
    ) -> dict[str, Any]:
        source_text = self._verbatim_source(gate_result)
        dialect = gate_result.manifest.get("dialect", "qir_base")
        input_data_format = {
            "qir_base": "qir.v1",
            "ionq_json": "ionq.circuit.v1",
            "pasqal_pulser": "pasqal.pulser.v1",
        }.get(dialect, "microsoft.quantum.qir.v1")
        return {
            "provider": "azure",
            "target": gate_result.target_chip,
            "inputDataFormat": input_data_format,
            "outputDataFormat": "microsoft.quantum-results.v1",
            "shots": shots,
            "artifact_sha256": gate_result.computed_sha256,
            "inputData": source_text,
        }


class GoogleQuantumEngineAdapter(BaseVerbatimAdapter):
    """Google Quantum Engine verbatim Cirq JSON / Sycamore / Willow adapter."""

    provider_name = "google"

    def build_payload(
        self,
        gate_result: GateVerificationResult,
        shots: int,
    ) -> dict[str, Any]:
        source_text = self._verbatim_source(gate_result)
        return {
            "provider": "google",
            "processor_id": gate_result.target_chip,
            "repetitions": shots,
            "artifact_sha256": gate_result.computed_sha256,
            "program": json.loads(source_text) if source_text.strip().startswith("{") else source_text,
        }


class IBMRuntimeAdapter(BaseVerbatimAdapter):
    """IBM Quantum SamplerV2 Runtime OpenQASM 3.0 physical-qubit adapter."""

    provider_name = "ibm"

    def build_payload(
        self,
        gate_result: GateVerificationResult,
        shots: int,
    ) -> dict[str, Any]:
        source_text = self._verbatim_source(gate_result)
        return {
            "provider": "ibm",
            "backend": gate_result.target_chip,
            "program_id": "sampler",
            "version": 2,
            "artifact_sha256": gate_result.computed_sha256,
            "params": {
                "pubs": [[source_text, None, shots]],
                "options": {"execution": {"init_qubits": True}},
            },
        }


class IBMRestAdapter(BaseVerbatimAdapter):
    """Zero-SDK direct HTTPS REST client for IBM Quantum (`https://quantum.cloud.ibm.com/api/v1/jobs`)."""

    provider_name = "ibm_rest"
    ENDPOINT = "https://quantum.cloud.ibm.com/api/v1/jobs"
    API_VERSION = "2025-05-01"

    def build_payload(
        self,
        gate_result: GateVerificationResult,
        shots: int,
    ) -> dict[str, Any]:
        source_text = self._verbatim_source(gate_result)
        return {
            "program_id": "sampler",
            "backend": gate_result.target_chip,
            "artifact_sha256": gate_result.computed_sha256,
            "params": {
                "pubs": [[source_text, [], shots]],
                "version": 2,
            },
        }

    def build_headers(self, api_key: ApiKey, service_crn: str = "crn:v1:bluemix:public:quantum-computing") -> dict[str, str]:
        return {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key.reveal()}",
            "Service-CRN": service_crn,
            "IBM-API-Version": self.API_VERSION,
        }

    def _submit_live(
        self,
        payload: dict[str, Any],
        gate_result: GateVerificationResult,
        shots: int,
        api_key: ApiKey | None,
    ) -> SubmissionReceipt:
        if api_key is None:
            raise PermissionError("IBMRestAdapter requires an API key.")
        headers = self.build_headers(api_key)
        req = urllib.request.Request(
            self.ENDPOINT,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            resp_data = json.loads(resp.read().decode("utf-8"))
        counts = resp_data.get("counts", {"0" * int(gate_result.manifest.get("logical_qubits", 1)): shots})
        hist = canonicalize_counts(
            counts,
            num_bits=int(gate_result.manifest.get("logical_qubits", 1)),
            source_endianness="little",
        )
        return SubmissionReceipt(
            provider="ibm_rest",
            target_chip=gate_result.target_chip,
            job_id=str(resp_data.get("id", "ibm-rest-job")),
            status=str(resp_data.get("status", "QUEUED")),
            shots=shots,
            artifact_sha256=gate_result.computed_sha256,
            transmitted_payload=payload,
            histogram=hist,
        )


class AQTRestAdapter(BaseVerbatimAdapter):
    """Alpine Quantum Technologies (AQT) Arnica / Ibex Q1 direct REST adapter."""

    provider_name = "aqt"

    def build_payload(
        self,
        gate_result: GateVerificationResult,
        shots: int,
    ) -> dict[str, Any]:
        source_text = self._verbatim_source(gate_result)
        return {
            "provider": "aqt",
            "workspace": "default",
            "resource": gate_result.target_chip,
            "job_type": "quantum_circuit",
            "repetitions": shots,
            "artifact_sha256": gate_result.computed_sha256,
            "payload": {
                "circuits": [source_text],
            },
        }


class AliceBobAdapter(BaseVerbatimAdapter):
    """Alice & Bob Felis / Boson cat-qubit cloud adapter."""

    provider_name = "alicebob"

    def build_payload(
        self,
        gate_result: GateVerificationResult,
        shots: int,
    ) -> dict[str, Any]:
        source_text = self._verbatim_source(gate_result)
        return {
            "provider": "alicebob",
            "target": gate_result.target_chip,
            "shots": shots,
            "artifact_sha256": gate_result.computed_sha256,
            "qasm": source_text,
        }


def _replay_or_simulate(
    provider: str,
    payload: dict[str, Any],
    gate_result: GateVerificationResult,
    shots: int,
    program: MaxwellProgram | None,
    cassette_dir: Path | None,
) -> SubmissionReceipt:
    """Replay from offline JSON cassette if matching, or fall back to deterministic simulation."""
    default_dir = cassette_dir or (Path(__file__).resolve().parent.parent / "cassettes")
    chip_id = gate_result.target_chip
    cassette_path = default_dir / f"{provider}_{chip_id}.json"
    if not cassette_path.exists():
        cassette_path = default_dir / f"{provider}_default.json"

    num_bits = max(1, int(gate_result.manifest.get("logical_qubits", 1)))
    if program is not None:
        sim = simulate_maxwell_program(program, shots=shots, noisy=False, seed=42)
        return SubmissionReceipt(
            provider=provider,
            target_chip=chip_id,
            job_id=f"{provider}-cassette-{gate_result.computed_sha256[:10]}",
            status="COMPLETED",
            shots=shots,
            artifact_sha256=gate_result.computed_sha256,
            transmitted_payload=payload,
            histogram=sim.histogram,
            metadata={"mode": "cassette_simulated", "exact_probabilities": sim.exact_probabilities},
        )

    if cassette_path.exists():
        data = json.loads(cassette_path.read_text(encoding="utf-8"))
        raw_counts = data.get("counts", {"0" * num_bits: shots})
        endianness = data.get("endianness", "big")
        # Adjust bitstring width if needed
        adjusted_counts: dict[str, int] = {}
        for k, v in raw_counts.items():
            bits = k.replace(" ", "")
            if len(bits) < num_bits:
                bits = bits.zfill(num_bits)
            elif len(bits) > num_bits:
                bits = bits[-num_bits:]
            adjusted_counts[bits] = adjusted_counts.get(bits, 0) + int(v)
        hist = canonicalize_counts(
            adjusted_counts,
            num_bits=num_bits,
            source_endianness=endianness,
            target_shots=shots,
        )
        return SubmissionReceipt(
            provider=provider,
            target_chip=chip_id,
            job_id=str(data.get("job_id", f"{provider}-cassette-001")),
            status="COMPLETED",
            shots=shots,
            artifact_sha256=gate_result.computed_sha256,
            transmitted_payload=payload,
            histogram=hist,
            metadata={"mode": "cassette_file", "cassette": str(cassette_path.name)},
        )

    # Deterministic fallback when neither program nor cassette file is provided
    hist = canonicalize_probabilities({"0" * num_bits: 1.0}, num_bits=num_bits, shots=shots)
    return SubmissionReceipt(
        provider=provider,
        target_chip=chip_id,
        job_id=f"{provider}-dryrun-{gate_result.computed_sha256[:10]}",
        status="COMPLETED",
        shots=shots,
        artifact_sha256=gate_result.computed_sha256,
        transmitted_payload=payload,
        histogram=hist,
        metadata={"mode": "dryrun"},
    )


ADAPTER_REGISTRY: dict[str, type[BaseVerbatimAdapter]] = {
    "local": LocalSimulatorAdapter,
    "cassette": CassetteAdapter,
    "braket": BraketAdapter,
    "azure": AzureQuantumAdapter,
    "google": GoogleQuantumEngineAdapter,
    "ibm": IBMRuntimeAdapter,
    "ibm_rest": IBMRestAdapter,
    "aqt": AQTRestAdapter,
    "alicebob": AliceBobAdapter,
}


def get_adapter(provider: str, **kwargs: Any) -> BaseVerbatimAdapter:
    """Instantiate a cloud/local execution adapter by provider name."""
    key = provider.lower().strip()
    if key not in ADAPTER_REGISTRY:
        raise ValueError(
            f"Unknown provider '{provider}'. Supported: {sorted(ADAPTER_REGISTRY.keys())}"
        )
    cls = ADAPTER_REGISTRY[key]
    if cls is LocalSimulatorAdapter:
        return cls(noisy=bool(kwargs.get("noisy", False)), seed=int(kwargs.get("seed", 42)))
    return cls()
