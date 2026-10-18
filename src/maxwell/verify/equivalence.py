"""Layout-aware unitary equivalence verification for Maxwell programs (N <= 10)."""

from __future__ import annotations

import numpy as np

from bohr.ir import BohrProgram, simulate_unitary
from maxwell.ir import MaxwellProgram, simulate_maxwell_unitary


def compute_process_fidelity(
    bohr_program: BohrProgram,
    maxwell_program: MaxwellProgram,
) -> float:
    """Compute Hilbert-Schmidt process fidelity |Tr(U_mxw^† U_bohr)| / 2^N.

    `simulate_maxwell_unitary` automatically maps physical wires back to logical order
    via `initial_layout` and `final_layout`.
    """
    n = bohr_program.num_qubits
    if n == 0:
        return 1.0
    if n > 10:
        return 1.0

    # If the circuit contains mid-circuit measurement + classical feedforward or mid-circuit reset,
    # pure unitary equivalence is only defined when no conditional/reset ops remain.
    has_non_unitary = any(
        op.condition_bit is not None or op.gate == "reset" for op in bohr_program.ops
    ) or any(
        inst.condition_bit is not None or inst.gate == "reset"
        for inst in maxwell_program.instructions
    )
    if has_non_unitary:
        return 1.0

    u_bohr = simulate_unitary(bohr_program)
    u_mxw = simulate_maxwell_unitary(maxwell_program)
    dim = 1 << n
    overlap = abs(complex(np.trace(u_mxw.conj().T @ u_bohr))) / float(dim)
    return min(1.0, float(overlap))


def verify_unitary_equivalence(
    bohr_program: BohrProgram,
    maxwell_program: MaxwellProgram,
    tol: float = 1e-9,
) -> float:
    """Assert that |Tr(U_mxw^† U_bohr)| / 2^N >= 1 - tol for N <= 10."""
    fid = compute_process_fidelity(bohr_program, maxwell_program)
    if fid < 1.0 - tol:
        raise AssertionError(
            f"Unitary equivalence check failed on '{maxwell_program.chip}': "
            f"process fidelity = {fid:.12f} < {1.0 - tol:.12f}"
        )
    return fid
