"""Comprehensive unit and verification tests for the Feynman (.fyn) language front-end."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from bohr import simulate_unitary
from feynman import (
    FeynmanError,
    check_feynman,
    compile_feynman_to_bohr,
    load_grammar_text,
    lower_feynman,
    parse_feynman,
)
from feynman.cli import main as feynman_cli_main


def test_grammar_loads_and_parses_module() -> None:
    grammar = load_grammar_text()
    assert "module_decl" in grammar
    assert "compute_stmt" in grammar

    src = """
    module simple_bell {
        qreg q[2];
        creg c[2];
        h q[0];
        cx q[0], q[1];
        measure q[0..1] -> c[0..1];
    }
    """
    prog = parse_feynman(src)
    assert prog.module_name == "simple_bell"
    ctx = check_feynman(prog)
    assert ctx.num_qubits == 2
    assert ctx.num_clbits == 2


def test_rule_f1_unitarity_verifier_positive_and_negative() -> None:
    valid_src = """
    module valid_op {
        qreg q[1];
        operator hadamard[2] = [
            [1 / sqrt(2),  1 / sqrt(2)],
            [1 / sqrt(2), -1 / sqrt(2)]
        ];
        hadamard q[0];
    }
    """
    bohr = lower_feynman(valid_src)
    u = simulate_unitary(bohr)
    expected_h = np.array([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2)
    overlap = abs(np.trace(expected_h.conj().T @ u)) / 2.0
    assert overlap == pytest.approx(1.0, abs=1e-10)

    non_unitary_src = """
    module bad_op {
        qreg q[1];
        operator non_u[2] = [
            [1.0, 1.0],
            [0.0, 1.0]
        ];
        non_u q[0];
    }
    """
    with pytest.raises(FeynmanError) as exc_info:
        check_feynman(parse_feynman(non_unitary_src))
    assert exc_info.value.diagnostic.code == "F1"
    formatted = exc_info.value.format_diagnostic(non_unitary_src, filename="bad_op.fyn")
    assert "F1" in formatted
    assert "bad_op.fyn" in formatted


def test_rule_f2_ket_dimension_and_norm() -> None:
    valid_ket_src = """
    module valid_ket {
        qreg q[2];
        ket bell[4] = [1 / sqrt(2), 0, 0, 1 / sqrt(2)];
        prepare q[0..1] = bell;
    }
    """
    bohr = lower_feynman(valid_ket_src)
    u = simulate_unitary(bohr)
    state = u[:, 0]
    assert abs(state[0]) ** 2 == pytest.approx(0.5, abs=1e-9)
    assert abs(state[3]) ** 2 == pytest.approx(0.5, abs=1e-9)

    bad_dim_src = """
    module bad_ket_dim {
        qreg q[2];
        ket bad[3] = [1, 0, 0];
    }
    """
    with pytest.raises(FeynmanError) as exc_dim:
        check_feynman(parse_feynman(bad_dim_src))
    assert exc_dim.value.diagnostic.code == "F2"

    bad_norm_src = """
    module bad_ket_norm {
        qreg q[1];
        ket unnorm[2] = [1.0, 1.0];
    }
    """
    with pytest.raises(FeynmanError) as exc_norm:
        check_feynman(parse_feynman(bad_norm_src))
    assert exc_norm.value.diagnostic.code == "F2"


def test_rules_f3_f4_f5_f6_negative_diagnostics() -> None:
    # F3: Out-of-bounds qubit index
    f3_src = """
    module f3_test {
        qreg q[2];
        h q[5];
    }
    """
    with pytest.raises(FeynmanError) as exc_f3:
        check_feynman(parse_feynman(f3_src))
    assert exc_f3.value.diagnostic.code == "F3"

    # F4: No-cloning / duplicate wire operand in 2Q gate
    f4_src = """
    module f4_test {
        qreg q[2];
        cx q[0], q[0];
    }
    """
    with pytest.raises(FeynmanError) as exc_f4:
        check_feynman(parse_feynman(f4_src))
    assert exc_f4.value.diagnostic.code == "F4"

    # F5: Non-unitary measure inside compute block
    f5_src = """
    module f5_test {
        qreg q[2];
        creg c[2];
        compute {
            measure q[0] -> c[0];
        } action {
            z q[1];
        }
    }
    """
    with pytest.raises(FeynmanError) as exc_f5:
        check_feynman(parse_feynman(f5_src))
    assert exc_f5.value.diagnostic.code == "F5"

    # F6: Gate arity mismatch
    f6_src = """
    module f6_test {
        qreg q[2];
        cx q[0];
    }
    """
    with pytest.raises(FeynmanError) as exc_f6:
        check_feynman(parse_feynman(f6_src))
    assert exc_f6.value.diagnostic.code == "F6"


def test_bennett_compute_action_uncomputation_and_modifiers() -> None:
    src = """
    module bennett_and_modifiers {
        qreg q[3];
        x q[0];
        x q[1];
        compute {
            ccx q[0], q[1], q[2];
        } action {
            z q[2];
        }
        pow(0.5) x q[0];
        inverse pow(0.5) x q[0];
    }
    """
    bohr = compile_feynman_to_bohr(src)
    u = simulate_unitary(bohr)
    # Initial state |000> -> x q[0], x q[1] -> |110> -> phase flip via ancilla q[2] -> -|110>
    # In 3Q big-endian basis, |110> is index 6 (4 + 2 + 0)
    state = u[:, 0]
    assert abs(state[6]) ** 2 == pytest.approx(1.0, abs=1e-9)
    assert state[6].real == pytest.approx(-1.0, abs=1e-9)


def test_ising_and_rydberg_primitives_and_cli(tmp_path: Path) -> None:
    src = """
    module analog_primitives {
        qreg q[3];
        ising_minimize(steps=1, gamma=0.4, beta=0.3) q[0..2];
        rydberg_evolve(omega=2.5, delta=1.0, duration_ns=100.0) q[0..2];
    }
    """
    fyn_file = tmp_path / "analog.fyn"
    bhr_file = tmp_path / "analog.bhr"
    fyn_file.write_text(src, encoding="utf-8")

    rc = feynman_cli_main([str(fyn_file), "-o", str(bhr_file)])
    assert rc == 0
    assert bhr_file.exists()
    bhr_text = bhr_file.read_text(encoding="utf-8")
    assert "rzz" in bhr_text
    assert "rx" in bhr_text


def test_ctrl2_z_exact_6cx_ccz_lowering_and_grover_gate_counts() -> None:
    from bohr import optimize_bohr

    ccz_src = """
    module single_ccz {
        qreg q[3];
        ctrl(2) z q[0], q[1], q[2];
    }
    """
    bohr_ccz = lower_feynman(ccz_src)
    gate_ops = bohr_ccz.topological_ops(include_alloc=False)
    assert len(gate_ops) == 13
    assert sum(1 for op in gate_ops if op.op == "cx") == 6
    u_ccz = simulate_unitary(bohr_ccz)
    expected_ccz = np.diag([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0]).astype(np.complex128)
    fid = abs(np.trace(expected_ccz.conj().T @ u_ccz)) / 8.0
    assert fid == pytest.approx(1.0, abs=1e-10)

    # Verify 1-iteration and 2-iteration 3Q Grover Bohr op counts before and after -O3
    repo_root = Path(__file__).resolve().parents[1]
    grover_2iter_src = (repo_root / "examples" / "grover_3q_101.fyn").read_text(encoding="utf-8")
    grover_1iter_src = grover_2iter_src.replace("for iter in 0..2", "for iter in 0..1")

    bohr_1 = lower_feynman(grover_1iter_src)
    opt_1 = optimize_bohr(bohr_1, opt_level=3)
    assert len(bohr_1.ops) == 46
    assert len(opt_1.ops) <= 34

    bohr_2 = lower_feynman(grover_2iter_src)
    opt_2 = optimize_bohr(bohr_2, opt_level=3)
    assert len(bohr_2.ops) == 86
    assert len(opt_2.ops) <= 62

    # Direct ccz builtin gate and ccz_parity invalidation across intervening 2Q gates
    direct_ccz_src = """
    module direct_ccz_and_interleaved {
        qreg q[3];
        ccz q[0], q[1], q[2];
        cx q[0], q[1];
        ctrl(2) z q[0], q[1], q[2];
    }
    """
    bohr_interleaved = lower_feynman(direct_ccz_src)
    cx_ops = [op for op in bohr_interleaved.topological_ops(include_alloc=False) if op.op == "cx"]
    # Because an intervening 2Q gate `cx q[0], q[1]` acted between the two CCZs, parity reset to 0,
    # so both CCZs start with CX(1, 2) rather than alternating to CX(1, 0).
    assert cx_ops[0].qubits[0].index == 1 and cx_ops[0].qubits[1].index == 2
    assert cx_ops[7].qubits[0].index == 1 and cx_ops[7].qubits[1].index == 2


def test_higher_order_ctrl3_z_and_x_lowering_and_equivalence() -> None:
    from bohr import optimize_bohr

    for gate_name, diag_or_perm in (("z", "z"), ("x", "x")):
        src = f"""
        module ctrl3_{gate_name} {{
            qreg q[4];
            ctrl(3) {gate_name} q[0], q[1], q[2], q[3];
        }}
        """
        bohr_raw = lower_feynman(src)
        bohr_opt = optimize_bohr(bohr_raw, opt_level=3)
        u_raw = simulate_unitary(bohr_raw)
        u_opt = simulate_unitary(bohr_opt)
        expected = np.eye(16, dtype=np.complex128)
        if diag_or_perm == "z":
            expected[15, 15] = -1.0
        else:
            expected[14, 14] = 0.0
            expected[15, 15] = 0.0
            expected[14, 15] = 1.0
            expected[15, 14] = 1.0
        assert abs(np.trace(expected.conj().T @ u_raw)) / 16.0 == pytest.approx(1.0, abs=1e-9)
        assert abs(np.trace(expected.conj().T @ u_opt)) / 16.0 == pytest.approx(1.0, abs=1e-9)


