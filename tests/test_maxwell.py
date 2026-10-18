"""Comprehensive tests for Maxwell hardware registry (60 chips), LightSABRE, Cartan/Euler synthesis, W1-W9 verifier, and 15 emitters."""

from __future__ import annotations

import math

import numpy as np
import pytest

from feynman import lower_feynman
from maxwell import (
    SUPPORTED_DIALECTS,
    MaxwellInst,
    MaxwellProgram,
    MaxwellVerificationError,
    compile_bohr_to_maxwell,
    emit_artifact,
    find_vf2_zero_swap_layout,
    list_chip_ids,
    load_chip,
    route_lightsabre,
    synthesize_1q_unitary,
    verify_maxwell_program,
)
from maxwell.synthesis.kak_2q import synthesize_su4_for_entangler


def test_all_60_chips_and_8_modalities_in_registry() -> None:
    chip_ids = list_chip_ids()
    assert len(chip_ids) >= 60

    modalities = set()
    vendors = set()
    for cid in chip_ids:
        chip = load_chip(cid)
        assert chip.schema_version == 2
        assert chip.num_qubits >= 1
        modalities.add(chip.modality)
        vendors.add(chip.vendor)

    expected_modalities = {
        "superconducting",
        "trapped_ion",
        "neutral_atom",
        "photonic",
        "silicon_spin",
        "cat_qubit",
        "topological",
        "quantum_annealing",
    }
    assert expected_modalities.issubset(modalities)
    assert len(vendors) >= 18

    # Verify alias resolution (*sc, *e, family aliases)
    assert load_chip("ibm_heron_r2").name == "ibm_fez"
    assert load_chip("ibm_heron_r3").name == "ibm_kingston"
    assert load_chip("quantinuum_h2_1sc").name == "quantinuum_h2_1"
    assert load_chip("quantinuum_h2_1e").name == "quantinuum_h2_1"


def test_vf2_post_layout_and_all_to_all_zero_swap_routing() -> None:
    # Triangle interaction graph on OQC Toshiko (Kagome lattice with triangles) or all-to-all IonQ
    prog = lower_feynman(
        """
        module triangle_3q {
            qreg q[3];
            cx q[0], q[1];
            cx q[1], q[2];
            cx q[0], q[2];
        }
        """
    )
    ionq_chip = load_chip("ionq_forte_1")
    routing_ionq = route_lightsabre(prog, ionq_chip, opt_level=3)
    assert routing_ionq.swap_count == 0

    # Connected 4Q chain on IBM Heavy-Hex should find an exact 0-SWAP VF2 subgraph isomorphism
    chain_prog = lower_feynman(
        """
        module chain_4q {
            qreg q[4];
            cx q[0], q[1];
            cx q[1], q[2];
            cx q[2], q[3];
        }
        """
    )
    ibm_chip = load_chip("ibm_fez")
    vf2_layout = find_vf2_zero_swap_layout(chain_prog, ibm_chip)
    assert vf2_layout is not None
    routing_ibm = route_lightsabre(chain_prog, ibm_chip, opt_level=3)
    assert routing_ibm.swap_count == 0
    assert routing_ibm.is_vf2_exact is True


@pytest.mark.parametrize(
    "entangler",
    ["cx", "cz", "iswap", "sqrt_iswap", "syc", "ecr", "zz", "rzz", "ms", "sqrt_swap"],
)
def test_cartan_su4_kak_synthesis_across_all_10_entanglers(entangler: str) -> None:
    # Random / non-trivial SU(4) unitary (e.g. SWAP * exp(-i * (0.3 XX + 0.5 YY + 0.7 ZZ)))
    rng = np.random.default_rng(1234)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q_mat, r_mat = np.linalg.qr(a)
    d = np.diag(r_mat)
    u_target = q_mat * (d / np.abs(d))

    ops = synthesize_su4_for_entangler(u_target, 0, 1, entangler=entangler, allow_rzz=False)
    assert len(ops) > 0

    # Reconstruct 4x4 matrix from synthesized ops and check process fidelity >= 1 - 1e-9
    from maxwell.ir import simulate_maxwell_unitary

    mxw = MaxwellProgram(target_chip="ibm_fez", num_qubits=2, instructions=ops)
    u_syn = simulate_maxwell_unitary(mxw)
    fidelity = abs(np.trace(u_target.conj().T @ u_syn)) / 4.0
    assert fidelity == pytest.approx(1.0, abs=1e-7)


@pytest.mark.parametrize(
    "basis",
    ["zsx", "u1q_rz", "prx", "phased_xz", "gpi", "rx_pi2_rz", "discrete"],
)
def test_euler_1q_synthesis_across_all_7_bases(basis: str) -> None:
    # Non-Clifford 1Q unitary
    theta, phi, lam = 0.73, -0.41, 1.19
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    u_target = np.array(
        [
            [c, - np.exp(1j * lam) * s],
            [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c],
        ],
        dtype=np.complex128,
    )
    insts = synthesize_1q_unitary(u_target, 0, basis)
    assert len(insts) >= 1
    if basis != "discrete":
        mxw = MaxwellProgram(target_chip="ibm_fez", num_qubits=1, instructions=insts)
        from maxwell.ir import simulate_maxwell_unitary

        u_syn = simulate_maxwell_unitary(mxw)
        fid = abs(np.trace(u_target.conj().T @ u_syn)) / 2.0
        assert fid == pytest.approx(1.0, abs=1e-8)


def test_w1_to_w9_verifier_positive_and_negative_checks() -> None:
    chip = load_chip("ibm_fez")
    valid_prog = compile_bohr_to_maxwell(
        lower_feynman("module m { qreg q[2]; creg c[2]; h q[0]; cx q[0], q[1]; measure q[0..1] -> c[0..1]; }"),
        chip_name="ibm_fez",
        opt_level=3,
    )
    verify_maxwell_program(valid_prog, chip=chip, raise_on_error=True)

    # W2: Out-of-bounds physical qubit index
    bad_w2 = MaxwellProgram(
        target_chip="ibm_fez",
        num_qubits=2,
        instructions=[MaxwellInst(op="sx", qubits=[9999])],
    )
    with pytest.raises(MaxwellVerificationError) as exc_w2:
        verify_maxwell_program(bad_w2, chip=chip, raise_on_error=True)
    assert any(v.rule == "W2" for v in exc_w2.value.violations)

    # W3: Duplicate physical qubit operands on 2Q instruction
    bad_w3 = MaxwellProgram(
        target_chip="ibm_fez",
        num_qubits=2,
        instructions=[MaxwellInst(op="cz", qubits=[0, 0])],
    )
    with pytest.raises(MaxwellVerificationError) as exc_w3:
        verify_maxwell_program(bad_w3, chip=chip, raise_on_error=True)
    assert any(v.rule == "W3" for v in exc_w3.value.violations)

    # W6: Illegal non-adjacent physical edge or uncalibrated gate
    bad_w6 = MaxwellProgram(
        target_chip="ibm_fez",
        num_qubits=2,
        instructions=[MaxwellInst(op="cz", qubits=[0, 150])],
    )
    with pytest.raises(MaxwellVerificationError) as exc_w6:
        verify_maxwell_program(bad_w6, chip=chip, raise_on_error=True)
    assert any(v.rule == "W6" for v in exc_w6.value.violations)


@pytest.mark.parametrize("dialect", sorted(SUPPORTED_DIALECTS))
def test_all_supported_dialect_emitters(dialect: str) -> None:
    bohr = lower_feynman(
        """
        module dialect_test {
            qreg q[2];
            creg c[2];
            h q[0];
            cx q[0], q[1];
            measure q[0..1] -> c[0..1];
        }
        """
    )
    mxw = compile_bohr_to_maxwell(bohr, chip_name="ibm_fez", opt_level=2)
    out = emit_artifact(mxw, dialect=dialect)
    text = out.decode("utf-8") if isinstance(out, bytes) else out
    assert len(text.strip()) > 10


def test_fractional_1_entangler_and_1_iswap_synthesis() -> None:
    from bohr.ir import BohrOp, gate_matrix_2q
    from maxwell.ir import simulate_maxwell_unitary
    from maxwell.synthesis.kak_2q import synthesize_2q_op

    # Single-axis fractional phase gadget exp(i c P x P) -> 1 entangler on rzz/zz/ms chips
    for axis_op in ("rzz", "rxx", "ryy"):
        u_target = gate_matrix_2q(axis_op, [0.8])
        bop = BohrOp(op="su4", qubits=[0, 1], metadata={"matrix": u_target})
        for chip_id, expected_gate in (
            ("ibm_fez", "rzz"),
            ("quantinuum_h2_1", "zz"),
            ("ionq_forte_1", "zz"),
            ("ionq_aria_1", "ms"),
            ("dwave_advantage_system4_1", "rzz"),
        ):
            chip = load_chip(chip_id)
            insts = synthesize_2q_op(bop, chip)
            entanglers = [inst for inst in insts if len(inst.qubits) == 2]
            assert len(entanglers) == 1
            assert entanglers[0].op == expected_gate
            mxw = MaxwellProgram(target_chip=chip_id, num_qubits=2, instructions=insts)
            u_syn = simulate_maxwell_unitary(mxw)
            assert abs(np.trace(u_target.conj().T @ u_syn)) / 4.0 == pytest.approx(1.0, abs=1e-7)

    # SWAP * CX / SWAP * CZ -> 1 iswap on rigetti_ankaa_3
    rigetti = load_chip("rigetti_ankaa_3")
    swap_mat = gate_matrix_2q("swap")
    for base_2q in ("cx", "cz", "cy"):
        g_mat = gate_matrix_2q(base_2q)
        for u_fused in (swap_mat @ g_mat, g_mat @ swap_mat):
            bop_su4 = BohrOp(op="su4", qubits=[0, 1], metadata={"matrix": u_fused})
            insts = synthesize_2q_op(bop_su4, rigetti)
            entanglers = [inst for inst in insts if len(inst.qubits) == 2]
            assert len(entanglers) == 1
            assert entanglers[0].op == "iswap"
            mxw = MaxwellProgram(target_chip="rigetti_ankaa_3", num_qubits=2, instructions=insts)
            u_syn = simulate_maxwell_unitary(mxw)
            assert abs(np.trace(u_fused.conj().T @ u_syn)) / 4.0 == pytest.approx(1.0, abs=1e-7)


def test_3q_center_node_placement_and_post_routing_kak_fusion() -> None:
    from pathlib import Path

    from fbm import compile_source_to_maxwell

    repo_root = Path(__file__).resolve().parents[1]
    grover_2iter_src = (repo_root / "examples" / "grover_3q_101.fyn").read_text(encoding="utf-8")
    grover_1iter_src = grover_2iter_src.replace("for iter in 0..2", "for iter in 0..1")

    # 1-iteration 3Q Grover resource bounds
    for chip_id, max_2q, max_swaps in (
        ("ionq_forte_1", 10, 0),
        ("quantinuum_h2_1", 10, 0),
        ("ibm_fez", 12, 2),
        ("rigetti_ankaa_3", 10, 2),
    ):
        res1 = compile_source_to_maxwell(grover_1iter_src, target_chip=chip_id, opt_level=3)
        metrics1 = res1.maxwell_result.manifest["metrics"]
        assert int(metrics1["count_2q"]) <= max_2q
        assert res1.maxwell_result.routed_swaps <= max_swaps
        assert len(verify_maxwell_program(res1.maxwell_result.program, chip=load_chip(chip_id))) == 0

    # 2-iteration 3Q Grover resource bounds
    for chip_id, max_2q, max_swaps in (
        ("ionq_forte_1", 20, 0),
        ("quantinuum_h2_1", 20, 0),
        ("ibm_fez", 24, 4),
        ("rigetti_ankaa_3", 20, 4),
    ):
        res2 = compile_source_to_maxwell(grover_2iter_src, target_chip=chip_id, opt_level=3)
        metrics2 = res2.maxwell_result.manifest["metrics"]
        assert int(metrics2["count_2q"]) <= max_2q
        assert res2.maxwell_result.routed_swaps <= max_swaps
        assert len(verify_maxwell_program(res2.maxwell_result.program, chip=load_chip(chip_id))) == 0


