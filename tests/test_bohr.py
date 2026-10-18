"""Comprehensive unit tests for Bohr Linear Quantum SSA IR, codecs, OpenQASM importer, and optimizer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bohr import (
    BohrProgram,
    dump_bhr,
    dump_bhr_json,
    load_bhr,
    load_bhr_json,
    optimize_bohr,
    parse_qasm_to_bohr,
    simulate_unitary,
    to_bhr_dict,
    validate_bhr_json,
)
from bohr.cli import main as bohr_cli_main
from feynman import lower_feynman


def test_linear_quantum_ssa_invariants_and_roundtrip() -> None:
    prog = BohrProgram(module_name="ssa_test", num_qubits=3, num_clbits=3)
    prog.append_op("h", [0])
    prog.append_op("cx", [0, 1])
    prog.append_op("cz", [1, 2])
    prog.append_op("measure", [0], clbits=[0])
    prog.verify_linearity()

    # Check rustworkx.PyDAG per-token degree <= 1 invariant
    for node_idx in prog.dag.node_indices():
        # Every quantum wire edge connects a single producer to a single consumer
        assert prog.dag.in_degree(node_idx) <= 2
        assert prog.dag.out_degree(node_idx) <= 2

    # Text (.bhr) round-trip
    bhr_text = dump_bhr(prog)
    reloaded_text = load_bhr(bhr_text)
    reloaded_text.verify_linearity()
    assert len(reloaded_text.ops) == len(prog.ops)

    # JSON (.bhr.json) round-trip + JSON Schema validation
    bhr_dict = to_bhr_dict(prog)
    validate_bhr_json(bhr_dict)
    bhr_json_str = dump_bhr_json(prog)
    reloaded_json = load_bhr_json(bhr_json_str)
    reloaded_json.verify_linearity()
    assert reloaded_json.num_qubits == 3


def test_openqasm_importer_qasm2_and_qasm3() -> None:
    qasm2 = """
    OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[3];
    creg c[3];
    h q[0];
    cx q[0], q[1];
    ccx q[0], q[1], q[2];
    measure q -> c;
    """
    prog2 = parse_qasm_to_bohr(qasm2)
    prog2.verify_linearity()
    assert prog2.num_qubits == 3
    assert prog2.num_clbits == 3

    qasm3 = """
    OPENQASM 3.0;
    include "stdgates.inc";
    qubit[2] q;
    bit[2] c;
    h q[0];
    cx q[0], q[1];
    c[0] = measure q[0];
    c[1] = measure q[1];
    """
    prog3 = parse_qasm_to_bohr(qasm3)
    prog3.verify_linearity()
    u = simulate_unitary(prog3)
    assert abs(u[0, 0]) ** 2 == pytest.approx(0.5, abs=1e-9)
    assert abs(u[3, 0]) ** 2 == pytest.approx(0.5, abs=1e-9)


def test_16_round_fixed_point_optimizer_passes_and_unitary_equivalence() -> None:
    src = """
    module opt_stress {
        qreg q[3];
        creg c[3];

        // 1. Constant propagation (rz(0)) + 2. Inverse cancellation (h-h, cx-cx)
        rz(0.0) q[0];
        h q[0];
        h q[0];
        cx q[0], q[1];
        cx q[0], q[1];

        // 3. Coaxial rotation merging + 6. SU(2) 1Q fusion
        rz(0.3) q[0];
        rz(0.5) q[0];
        rx(0.4) q[0];
        rz(0.2) q[0];

        // 4. Commutation push across CX + 5. Phase polynomial CNOT-RZ-CNOT merge
        cx q[0], q[1];
        rz(0.25) q[1];
        cx q[0], q[1];
        cx q[0], q[1];
        rz(0.75) q[1];
        cx q[0], q[1];

        // 7. Pre-routing 2Q SU(4) KAK consolidation (4 CX gates on same pair -> <= 3 CX)
        cx q[1], q[2];
        ry(0.3) q[1];
        rx(0.4) q[2];
        cx q[2], q[1];
        rz(0.5) q[1];
        cx q[1], q[2];
        ry(0.2) q[2];
        cx q[2], q[1];

        // 8. Dead Z-diagonal gate before terminal computational-basis measurement
        rz(1.234) q[2];
        z q[2];
        measure q[0..2] -> c[0..2];
    }
    """
    raw = lower_feynman(src)
    # Remove trailing dead Z gates from a pure-unitary copy to compare unitary before dead-gate elim
    unitary_src = src.replace("rz(1.234) q[2];", "").replace("z q[2];", "").replace("measure q[0..2] -> c[0..2];", "")
    raw_u_prog = lower_feynman(unitary_src)
    u_before = simulate_unitary(raw_u_prog)

    for level in (0, 1, 2, 3):
        opt_u_prog = optimize_bohr(raw_u_prog, opt_level=level)
        opt_u_prog.verify_linearity()
        u_after = simulate_unitary(opt_u_prog)
        dim = u_before.shape[0]
        fid = abs(np.trace(u_before.conj().T @ u_after)) / dim
        assert fid == pytest.approx(1.0, abs=1e-9)

    opt3 = optimize_bohr(raw, opt_level=3)
    opt3.verify_linearity()
    assert len(opt3.ops) < len(raw.ops)


def test_bohr_cli_execution(tmp_path: Path) -> None:
    bhr_in = tmp_path / "in.qasm"
    bhr_out = tmp_path / "out.bhr.json"
    bhr_in.write_text(
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\ncx q[0], q[1];\n',
        encoding="utf-8",
    )
    rc = bohr_cli_main([str(bhr_in), "-O3", "-o", str(bhr_out)])
    assert rc == 0
    assert bhr_out.exists()


def test_cartan_kak_2cx_iswap_synthesis() -> None:
    from bohr.ir import gate_matrix_2q

    prog = BohrProgram(module_name="iswap_test", num_qubits=2)
    u_orig = gate_matrix_2q("iswap")
    prog.append_op("su4", [0, 1], unitary_matrix=u_orig)
    opt = optimize_bohr(prog, opt_level=3)
    opt.verify_linearity()
    assert opt.two_qubit_gate_count() == 2
    u_opt = simulate_unitary(opt)
    fid = abs(np.trace(u_orig.conj().T @ u_opt)) / 4.0
    assert fid == pytest.approx(1.0, abs=1e-9)


def test_cartan_kak_1cx_exact_synthesis_and_qasm_ccz() -> None:
    import math

    from bohr.ir import gate_matrix_1q, gate_matrix_2q
    from bohr.passes.su4_consolidate import cartan_kak_decompose, synthesize_cartan_to_cx_ops

    # Single-CX-equivalent unitaries across all 3 Cartan axes and local SU(2) dressings
    cx_mat = gate_matrix_2q("cx")
    cz_mat = gate_matrix_2q("cz")
    cy_mat = gate_matrix_2q("cy")
    swap_mat = gate_matrix_2q("swap")
    rev_cx = swap_mat @ cx_mat @ swap_mat
    dressed = np.kron(gate_matrix_1q("ry", [0.7]), gate_matrix_1q("rx", [-1.1])) @ cz_mat @ np.kron(
        gate_matrix_1q("rz", [0.4]), gate_matrix_1q("ry", [0.9])
    )

    for u_target in (cx_mat, cz_mat, cy_mat, rev_cx, dressed):
        _, _, _, (cx_c, cy_c, cz_c), _, _ = cartan_kak_decompose(u_target)
        assert abs(cx_c) <= 0.25 * math.pi + 1e-6
        assert abs(cy_c) <= 0.25 * math.pi + 1e-6
        assert abs(cz_c) <= 0.25 * math.pi + 1e-6

        ops, gp = synthesize_cartan_to_cx_ops(u_target, 0, 1)
        assert sum(1 for op in ops if op.op == "cx") == 1
        tmp = BohrProgram(num_qubits=2)
        tmp.global_phase = gp
        for op in ops:
            tmp.append_op(op.op, op.qubits, op.params)
        u_syn = simulate_unitary(tmp)
        fid = abs(np.trace(u_target.conj().T @ u_syn)) / 4.0
        assert fid == pytest.approx(1.0, abs=1e-9)

    # Verify QASM ccz import uses exact 6-CX decomposition
    qasm_ccz = parse_qasm_to_bohr('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[3];\nccz q[0], q[1], q[2];\n')
    assert qasm_ccz.two_qubit_gate_count() == 6
    u_ccz = simulate_unitary(qasm_ccz)
    expected_ccz = np.diag([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0]).astype(np.complex128)
    assert abs(np.trace(expected_ccz.conj().T @ u_ccz)) / 8.0 == pytest.approx(1.0, abs=1e-10)

