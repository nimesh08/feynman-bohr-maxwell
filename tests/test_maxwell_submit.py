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
    get_adapter,
    simulate_maxwell_program,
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
