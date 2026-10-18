"""Comprehensive unit tests for maxwell_submit: ApiKey redaction, 7-point gate, Rule-5 verbatim adapters, and simulator."""

from __future__ import annotations

import copy

import pytest

from feynman import lower_feynman
from maxwell import compile_bohr_to_maxwell, load_chip
from maxwell_submit import (
    ADAPTER_REGISTRY,
    ApiKey,
    GateCheckError,
    SubmitRequest,
    canonicalize_counts,
    check_gate,
    submit_artifact,
)


def test_apikey_strict_redaction() -> None:
    secret = "sk-super-secret-quantum-token-9999"
    key = ApiKey(secret)

    assert repr(key) == "ApiKey(<redacted>)"
    assert str(key) == "<redacted>"
    assert f"{key}" == "<redacted>"
    assert f"{key!r}" == "ApiKey(<redacted>)"
    assert secret not in repr(key)
    assert secret not in str(key)
    assert key.expose() == secret


def test_7_point_safety_and_budget_gate_all_7_checks() -> None:
    bohr = lower_feynman(
        """
        module gate_test {
            qreg q[2];
            creg c[2];
            h q[0];
            cx q[0], q[1];
            measure q[0..1] -> c[0..1];
        }
        """
    )
    mxw = compile_bohr_to_maxwell(bohr, chip_name="ibm_fez", opt_level=3, shots=100)
    artifact_bytes = mxw.artifact_text.encode("utf-8")
    manifest = copy.deepcopy(mxw.manifest)

    # Valid check passes
    res = check_gate(manifest, artifact_bytes, shots=100, max_cost_usd=50.0, live=False)
    assert res.passed is True

    # Point 1: Offline-only / roadmap chip blocked in live mode
    mxw_roadmap = compile_bohr_to_maxwell(bohr, chip_name="microsoft_majorana_1", opt_level=1, check_equivalence=False)
    with pytest.raises(GateCheckError, match="status"):
        check_gate(
            mxw_roadmap.manifest,
            mxw_roadmap.artifact_text.encode("utf-8"),
            shots=100,
            live=True,
        )

    # Point 2: Chip identity mismatch between manifest and request
    req_mismatch = SubmitRequest(
        chip="ionq_forte_1",
        manifest=manifest,
        artifact_bytes=artifact_bytes,
        shots=100,
        mode="dry_run",
    )
    with pytest.raises(GateCheckError, match="chip"):
        check_gate(req_mismatch)

    # Point 3: Artifact SHA-256 tamper detection
    with pytest.raises(GateCheckError, match="SHA-256"):
        check_gate(manifest, artifact_bytes + b"\n// tampered", shots=100)

    # Point 4: Unverified topology blocked unless allow_unverified_topology=True
    chip_rec = load_chip("ibm_fez")
    unverified_chip = copy.deepcopy(chip_rec)
    unverified_chip.topology_verified = False
    req_unver = SubmitRequest(
        chip="ibm_fez",
        manifest=manifest,
        artifact_bytes=artifact_bytes,
        shots=100,
        allow_unverified_topology=False,
    )
    with pytest.raises(GateCheckError, match="topology"):
        check_gate(req_unver, record=unverified_chip)

    # Point 5: Hardware shot/gate capacity exceeded
    with pytest.raises(GateCheckError, match="shots"):
        check_gate(manifest, artifact_bytes, shots=999_999_999)

    # Point 6: Unacknowledged photonic post-selection blocked
    man_ps = copy.deepcopy(manifest)
    man_ps["post_select"] = {"0": 1}
    req_ps = SubmitRequest(
        chip="ibm_fez",
        manifest=man_ps,
        artifact_bytes=artifact_bytes,
        shots=100,
        allow_post_selection=False,
    )
    with pytest.raises(GateCheckError, match="post"):
        check_gate(req_ps)

    # Point 7: Budget guard (--max-cost-usd) exceeded on paid target
    mxw_paid = compile_bohr_to_maxwell(bohr, chip_name="rigetti_ankaa_3", opt_level=2, shots=2000)
    with pytest.raises(GateCheckError, match="cost"):
        check_gate(
            mxw_paid.manifest,
            mxw_paid.artifact_text.encode("utf-8"),
            shots=2000,
            max_cost_usd=0.01,
        )


@pytest.mark.parametrize(
    "provider",
    ["braket", "azure", "google", "ibm", "ibm_rest", "aqt", "alicebob", "cassette", "local"],
)
def test_rule_5_verbatim_cloud_adapters_and_cassettes(provider: str) -> None:
    assert provider in ADAPTER_REGISTRY
    bohr = lower_feynman(
        """
        module bell_adapter {
            qreg q[2];
            creg c[2];
            h q[0];
            cx q[0], q[1];
            measure q[0..1] -> c[0..1];
        }
        """
    )
    mxw = compile_bohr_to_maxwell(bohr, chip_name="ibm_fez", opt_level=3, shots=1024)
    receipt = submit_artifact(
        manifest_path=mxw.manifest,
        artifact_path=mxw.artifact_text.encode("utf-8"),
        provider=provider,
        shots=1024,
        program=mxw,
        api_key=ApiKey("test-redacted-token"),
        live=False,
    )
    assert receipt.status == "COMPLETED"
    assert sum(receipt.histogram.counts.values()) == 1024
    assert set(receipt.histogram.counts.keys()).issubset({"00", "11"})


def test_canonical_big_endian_histogram_conversion() -> None:
    # Little-endian '001' (c[0]=1, c[1]=0, c[2]=0) -> big-endian '100'
    counts_le = canonicalize_counts({"001": 700, "101": 300}, num_bits=3, source_endian="little")
    assert counts_le == {"100": 700, "101": 300}

    # Integer / hex keys
    counts_int = canonicalize_counts({1: 500, "0x3": 500}, num_bits=2, source_endian="little")
    assert counts_int == {"10": 500, "11": 500}


def test_braket_target_and_sv1_openqasm_normalization() -> None:
    from maxwell_submit.adapters import _prepare_sv1_openqasm, resolve_braket_target

    arn_sv1, reg_sv1 = resolve_braket_target("iqm_garnet", braket_device="sv1")
    assert arn_sv1 == "arn:aws:braket:::device/quantum-simulator/amazon/sv1"
    assert reg_sv1 == "us-east-1"

    arn_garnet, reg_garnet = resolve_braket_target("iqm_garnet")
    assert arn_garnet == "arn:aws:braket:eu-north-1::device/qpu/iqm/Garnet"
    assert reg_garnet == "eu-north-1"

    arn_aqt, reg_aqt = resolve_braket_target("aqt_ibex_q1")
    assert arn_aqt == "arn:aws:braket:eu-north-1::device/qpu/aqt/Ibex-Q1"
    assert reg_aqt == "eu-north-1"

    raw_qasm = (
        "OPENQASM 3.0;\n"
        "bit[2] c;\n"
        "#pragma braket verbatim\n"
        "box {\n"
        "  prx(1.570796327, 0) $1;\n"
        "  cz $1, $2;\n"
        "}\n"
        "c[0] = measure $1;\n"
        "c[1] = measure $2;\n"
    )
    sv1_qasm, clbit_map = _prepare_sv1_openqasm(raw_qasm, {"logical_qubits": 2})
    assert "qubit[2] q;" in sv1_qasm
    assert "#pragma braket verbatim" not in sv1_qasm
    assert "prx(" not in sv1_qasm
    assert "rx(1.570796327) q[0];" in sv1_qasm
    assert "cz q[0], q[1];" in sv1_qasm
    assert clbit_map == [0, 1]


def test_braket_live_boto3_submission_completed_and_queued(monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import json
    import sys
    from types import SimpleNamespace

    bohr = lower_feynman(
        """
        module bell_live {
            qreg q[2];
            creg c[2];
            h q[0];
            cx q[0], q[1];
            measure q[0..1] -> c[0..1];
        }
        """
    )
    mxw = compile_bohr_to_maxwell(
        bohr, chip_name="iqm_garnet", dialect="qasm3-braket", opt_level=3, shots=100
    )

    class FakeSTS:
        def get_caller_identity(self) -> dict[str, str]:
            return {"Account": "111120148237"}

    class FakeS3:
        def list_buckets(self) -> dict[str, object]:
            return {"Buckets": [{"Name": "amazon-braket-eu-north-1-111120148237"}]}

        def get_object(self, Bucket: str, Key: str) -> dict[str, object]:
            payload = json.dumps(
                {
                    "measurements": [[0, 0], [1, 1], [0, 0], [1, 1]],
                    "measuredQubits": [0, 1],
                }
            ).encode("utf-8")
            return {"Body": io.BytesIO(payload)}

    class FakeBraket:
        def __init__(self, status: str) -> None:
            self._status = status

        def create_quantum_task(self, **kwargs: object) -> dict[str, str]:
            return {
                "quantumTaskArn": "arn:aws:braket:eu-north-1:111120148237:quantum-task/mock-1234"
            }

        def get_quantum_task(self, **kwargs: object) -> dict[str, object]:
            return {
                "quantumTaskArn": "arn:aws:braket:eu-north-1:111120148237:quantum-task/mock-1234",
                "status": self._status,
                "outputS3Bucket": "amazon-braket-eu-north-1-111120148237",
                "outputS3Directory": "fbm-tasks/iqm_garnet/mock/mock-1234",
                "queueInfo": {"queue": "QUANTUM_TASKS_QUEUE", "position": "1"},
            }

    class FakeSession:
        def __init__(self, status: str = "COMPLETED", **kwargs: object) -> None:
            self._status = status

        def get_credentials(self) -> object:
            return SimpleNamespace(access_key="AKIAFAKE")

        def client(self, service: str, **kwargs: object) -> object:
            if service == "sts":
                return FakeSTS()
            if service == "s3":
                return FakeS3()
            if service == "braket":
                return FakeBraket(self._status)
            raise ValueError(service)

    monkeypatch.setitem(
        sys.modules,
        "boto3",
        SimpleNamespace(Session=lambda **kw: FakeSession("COMPLETED", **kw)),
    )
    rec_done = submit_artifact(
        manifest_path=mxw.manifest,
        artifact_path=mxw.artifact_text.encode("utf-8"),
        provider="braket",
        shots=100,
        max_cost_usd=15.0,
        api_key=ApiKey("aws-boto3-default-session"),
        live=True,
        wait_timeout_seconds=0.0,
    )
    assert rec_done.status == "COMPLETED"
    assert rec_done.histogram.counts == {"00": 2, "11": 2}

    monkeypatch.setitem(
        sys.modules,
        "boto3",
        SimpleNamespace(Session=lambda **kw: FakeSession("QUEUED", **kw)),
    )
    rec_queued = submit_artifact(
        manifest_path=mxw.manifest,
        artifact_path=mxw.artifact_text.encode("utf-8"),
        provider="braket",
        shots=100,
        max_cost_usd=15.0,
        api_key=ApiKey("aws-boto3-default-session"),
        live=True,
        wait_timeout_seconds=0.0,
    )
    assert rec_queued.status == "QUEUED"
    assert rec_queued.histogram.counts == {}
    assert rec_queued.metadata["queue_info"]["position"] == "1"

