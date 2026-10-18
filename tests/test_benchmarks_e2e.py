"""End-to-end tests for all 7 benchmark .fyn circuits across all 8 modalities, CLI tools, JSON-RPC server, and repo hygiene."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from fbm import compile_and_simulate, compile_source_to_maxwell
from fbm.cli import main as fbm_cli_main
from fbm.server import handle_rpc_call
from maxwell_submit import simulate_maxwell_program

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"


def test_benchmark_1_bell_2q() -> None:
    src = (EXAMPLES_DIR / "bell_2q.fyn").read_text(encoding="utf-8")
    _, sim = compile_and_simulate(src, target_chip="ibm_fez", opt_level=3, shots=2048, seed=42)
    probs = sim.exact_probabilities
    assert probs.get("00", 0.0) == pytest.approx(0.5, abs=1e-6)
    assert probs.get("11", 0.0) == pytest.approx(0.5, abs=1e-6)


def test_benchmark_2_ghz_8q() -> None:
    src = (EXAMPLES_DIR / "ghz_8q.fyn").read_text(encoding="utf-8")
    _, sim = compile_and_simulate(src, target_chip="quantinuum_h2_1", opt_level=3, shots=2048, seed=42)
    probs = sim.exact_probabilities
    assert probs.get("00000000", 0.0) == pytest.approx(0.5, abs=1e-6)
    assert probs.get("11111111", 0.0) == pytest.approx(0.5, abs=1e-6)


def test_benchmark_3_grover_3q_101() -> None:
    src = (EXAMPLES_DIR / "grover_3q_101.fyn").read_text(encoding="utf-8")
    for chip in ("ibm_fez", "ionq_forte_1", "quantinuum_h2_1", "oqc_toshiko"):
        _, sim = compile_and_simulate(src, target_chip=chip, opt_level=3, shots=2048, seed=42)
        p_101 = sim.exact_probabilities.get("101", 0.0)
        assert p_101 == pytest.approx(121.0 / 128.0, abs=1e-5)
        assert p_101 > 0.94


def test_benchmark_4_bv_5q_s1011() -> None:
    src = (EXAMPLES_DIR / "bv_5q_s1011.fyn").read_text(encoding="utf-8")
    _, sim = compile_and_simulate(src, target_chip="ibm_fez", opt_level=3, shots=1024, seed=42)
    probs = sim.exact_probabilities
    assert probs.get("1011", 0.0) == pytest.approx(1.0, abs=1e-6)


def test_benchmark_5_qft_4q_roundtrip() -> None:
    src = (EXAMPLES_DIR / "qft_4q_roundtrip.fyn").read_text(encoding="utf-8")
    _, sim = compile_and_simulate(src, target_chip="quantinuum_h2_1", opt_level=3, shots=1024, seed=42)
    probs = sim.exact_probabilities
    assert probs.get("0101", 0.0) == pytest.approx(1.0, abs=1e-6)


def test_benchmark_6_tfim_4q_trotter() -> None:
    src = (EXAMPLES_DIR / "tfim_4q_trotter.fyn").read_text(encoding="utf-8")
    compiled_ibm, sim_ibm = compile_and_simulate(src, target_chip="ibm_fez", opt_level=3, shots=1024, seed=42)
    compiled_ionq, sim_ionq = compile_and_simulate(src, target_chip="ionq_forte_1", opt_level=3, shots=1024, seed=42)
    for k, p_val in sim_ibm.exact_probabilities.items():
        assert sim_ionq.exact_probabilities.get(k, 0.0) == pytest.approx(p_val, abs=1e-5)


def test_benchmark_7_complex_teleported_grover_6q() -> None:
    src = (EXAMPLES_DIR / "complex_teleported_grover_6q.fyn").read_text(encoding="utf-8")
    _, sim = compile_and_simulate(src, target_chip="ibm_fez", opt_level=3, shots=2048, seed=42)
    probs = sim.exact_probabilities

    # Marginalize over c[2..4] (Grover target |101>) and c[5] (uncomputed ancilla = 0)
    p_grover_101 = sum(p for bitstr, p in probs.items() if bitstr[2:5] == "101")
    p_ancilla_0 = sum(p for bitstr, p in probs.items() if bitstr[5] == "0")
    assert p_grover_101 == pytest.approx(121.0 / 128.0, abs=1e-5)
    assert p_ancilla_0 == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize(
    "chip_id",
    [
        "ibm_fez",
        "ionq_forte_1",
        "pasqal_fresnel_100q",
        "quandela_ascella",
        "intel_tunnel_falls_12q",
        "alice_bob_boson_4",
        "microsoft_majorana_1",
        "dwave_advantage_4_1",
    ],
)
def test_cross_modality_compilation_across_all_8_modalities(chip_id: str) -> None:
    src = (EXAMPLES_DIR / "bell_2q.fyn").read_text(encoding="utf-8")
    res = compile_source_to_maxwell(
        src,
        target_chip=chip_id,
        opt_level=2,
        check_equivalence=(chip_id not in ("dwave_advantage_4_1", "microsoft_majorana_1")),
    )
    assert len(res.maxwell_result.artifact_text) > 10
    sim = simulate_maxwell_program(res.maxwell_result.program, shots=256, seed=42)
    assert sum(sim.histogram.counts.values()) == 256


def test_fbm_cli_and_json_rpc_server(tmp_path) -> None:
    bell_path = EXAMPLES_DIR / "bell_2q.fyn"
    out_qasm = tmp_path / "bell.qasm"

    assert fbm_cli_main(["compile", str(bell_path), "-t", "ibm_fez", "-o", str(out_qasm)]) == 0
    assert out_qasm.exists()
    assert (tmp_path / "bell.manifest.json").exists()

    assert fbm_cli_main(["verify", str(bell_path)]) == 0
    assert fbm_cli_main(["verify", str(tmp_path / "bell.manifest.json"), str(out_qasm)]) == 0
    assert fbm_cli_main(["chips", "--chip", "ibm_fez"]) == 0

    # JSON-RPC 2.0 handler checks
    chips_rpc = handle_rpc_call("fbm.chips", {})
    assert chips_rpc["count"] >= 60

    comp_rpc = handle_rpc_call(
        "fbm.compile_to_maxwell",
        {
            "source": bell_path.read_text(encoding="utf-8"),
            "target_chip": "ibm_fez",
            "opt_level": 3,
            "simulate": True,
            "shots": 512,
        },
    )
    assert "artifact_text" in comp_rpc
    assert "manifest" in comp_rpc
    assert sum(comp_rpc["histogram"]["counts"].values()) == 512


def test_repository_zero_legacy_or_internal_jargon() -> None:
    # Ensure zero legacy compiler names appear anywhere in src/, docs/, schemas/, or examples/
    forbidden = ("spin" + "or", "pho" + "tonc", "pho" + "non", "heisen" + "berg")
    for folder in ("src", "docs", "schemas", "examples"):
        base = REPO_ROOT / folder
        for path in base.rglob("*"):
            if path.is_file() and path.suffix in (".py", ".md", ".json", ".yaml", ".lark", ".fyn", ".mjs"):
                content = path.read_text(encoding="utf-8", errors="ignore").lower()
                for word in forbidden:
                    assert word not in content, f"Forbidden legacy identifier '{word}' found in {path}"
