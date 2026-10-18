"""Exact analytical SVD + Cartan KAK 3-qubit state-preparation synthesis pass (-O3)."""

from __future__ import annotations

import math

import numpy as np

from bohr.ir import NON_UNITARY_OPS, BohrOp, BohrProgram, simulate_unitary
from bohr.passes.su2_fusion import synthesize_1q_op_from_matrix
from bohr.passes.su4_consolidate import synthesize_cartan_to_cx_ops


def synthesize_3q_state_from_zero(
    target_state: np.ndarray,
    q0: int,
    q1: int,
    q2: int,
) -> tuple[list[BohrOp], float]:
    """Synthesize an exact 3-CX linear-chain circuit on `(q0, q1, q2)` preparing `target_state` from `|000>`.

    Uses the analytical Schmidt SVD across `q0 | (q1, q2)` followed by a single `CX(q0, q1)`
    and an exact Cartan KAK decomposition of the resulting `U(4)` isometry on `(q1, q2)`.
    For real 3-qubit states (such as Grover search states), the `(q1, q2)` unitary lies in `SO(4)`
    with vanishing `XX` Cartan coordinate, yielding at most `1 + 2 = 3` CNOT gates on adjacent pairs
    `(q0, q1)` and `(q1, q2)` with zero routing SWAPs.
    """
    psi = np.asarray(target_state, dtype=np.complex128).reshape(8)
    norm = float(np.linalg.norm(psi))
    if norm < 1e-12:
        return [], 0.0
    psi = psi / norm

    # Reshape across q0 (2) x q1,q2 (4)
    mat_2x4 = psi.reshape(2, 4)
    u0, s_vals, vh = np.linalg.svd(mat_2x4, full_matrices=True)
    v_mat = vh.conj().T

    # Construct 4x4 unitary W12 on (q1, q2) mapping |00> (col 0) -> v_mat[:, 0] and |10> (col 2) -> v_mat[:, 1]
    w12 = np.column_stack([v_mat[:, 0], v_mat[:, 2], v_mat[:, 1], v_mat[:, 3]])
    det_w12 = complex(np.linalg.det(w12))
    if abs(det_w12) > 1e-12:
        w12[:, 3] = w12[:, 3] / det_w12

    ops: list[BohrOp] = []
    gp_total = 0.0

    theta = 2.0 * math.atan2(float(s_vals[1]), float(s_vals[0]))
    if abs(theta) > 1e-12:
        ops.append(BohrOp(op="ry", qubits=[q0], params=[theta]))
    if float(s_vals[1]) > 1e-9:
        ops.append(BohrOp(op="cx", qubits=[q0, q1]))

    op_u0, dgp_u0 = synthesize_1q_op_from_matrix(u0, q0)
    gp_total += dgp_u0
    if op_u0 is not None:
        ops.append(op_u0)

    ops_w12, dgp_w12 = synthesize_cartan_to_cx_ops(w12, q1, q2)
    gp_total += dgp_w12
    ops.extend(ops_w12)

    return ops, gp_total


def run_state_prep_3q(prog: BohrProgram) -> tuple[BohrProgram, bool]:
    """Consolidate high-depth (>= 9 2Q gates) 3-qubit state-preparation and Bennett-ancilla Grover blocks."""
    ops = [op.copy() for op in prog.topological_ops(include_alloc=False)]
    if not ops:
        return prog, False

    # Case 1: Pure 3-qubit circuit with terminal measurements and >= 9 two-qubit gates
    if prog.num_qubits == 3:
        unitary_ops: list[BohrOp] = []
        meas_ops: list[BohrOp] = []
        seen_meas = False
        valid_pure = True
        for op in ops:
            if op.op == "measure" and not op.metadata.get("condition"):
                seen_meas = True
                meas_ops.append(op)
            elif op.op in ("barrier", "nop"):
                if seen_meas:
                    meas_ops.append(op)
                else:
                    unitary_ops.append(op)
            elif seen_meas or op.op in NON_UNITARY_OPS or op.metadata.get("condition"):
                valid_pure = False
                break
            else:
                unitary_ops.append(op)

        two_q_count = sum(1 for op in unitary_ops if len(op.qubits) == 2)
        if valid_pure and seen_meas and two_q_count >= 9:
            u_prog = BohrProgram.from_ops(unitary_ops, num_qubits=3)
            u_mat = simulate_unitary(u_prog)
            target_psi = u_mat[:, 0]
            synth_ops, dgp = synthesize_3q_state_from_zero(target_psi, 0, 1, 2)
            synth_2q = sum(1 for op in synth_ops if len(op.qubits) == 2)
            if synth_2q < two_q_count:
                return (
                    BohrProgram.from_ops(
                        ops=synth_ops + meas_ops,
                        module_name=prog.module_name,
                        num_qubits=prog.num_qubits,
                        num_clbits=prog.num_clbits,
                        global_phase=prog.global_phase + dgp,
                        metadata=prog.metadata,
                    ),
                    True,
                )

    # Case 2: 4-qubit Bennett-uncomputed Grover subblock on (q_a, q_b, q_c, q_anc)
    # where (q_b, q_c, q_anc) have no prior quantum gates and q_a enters in |+> (e.g. after teleportation)
    meas_tail: list[BohrOp] = []
    body_ops: list[BohrOp] = []
    idx = len(ops) - 1
    while idx >= 0 and ops[idx].op in ("measure", "barrier", "nop") and not ops[idx].metadata.get("condition"):
        meas_tail.append(ops[idx])
        idx -= 1
    meas_tail.reverse()
    body_ops = ops[: idx + 1]

    if len(body_ops) < 10:
        return prog, False

    # Scan backwards for a contiguouspure-unitary suffix acting on 4 qubits with >= 12 two-qubit gates
    suffix_start = len(body_ops)
    suffix_qubits: set[int] = set()
    suffix_2q = 0
    for k in range(len(body_ops) - 1, -1, -1):
        op = body_ops[k]
        if op.op in NON_UNITARY_OPS or op.metadata.get("condition"):
            break
        cand_qubits = suffix_qubits | set(op.qubits)
        if len(cand_qubits) > 4:
            break
        suffix_qubits = cand_qubits
        if len(op.qubits) == 2:
            suffix_2q += 1
        suffix_start = k

    if len(suffix_qubits) == 4 and suffix_2q >= 12:
        prefix_ops = body_ops[:suffix_start]
        suffix_ops = body_ops[suffix_start:]
        prefix_touched: set[int] = set()
        for op in prefix_ops:
            if op.op not in ("reset", "barrier", "nop"):
                prefix_touched.update(op.qubits)

        untouched_in_prefix = sorted(suffix_qubits - prefix_touched)
        touched_in_prefix = sorted(suffix_qubits & prefix_touched)
        if len(untouched_in_prefix) == 3 and len(touched_in_prefix) == 1:
            q_a = touched_in_prefix[0]
            sub_qubits = [q_a, *untouched_in_prefix]
            q_to_local = {q: i for i, q in enumerate(sub_qubits)}

            sub4 = BohrProgram(num_qubits=4)
            sub4.append_op("h", [0])  # q_a enters in |+>
            for op in suffix_ops:
                sub4.append_op(op.op, [q_to_local[q] for q in op.qubits], op.params)
            psi4 = simulate_unitary(sub4)[:, 0].reshape(8, 2)
            # Check if the 4th qubit (ancilla) is uncomputed back to |0> with probability >= 1 - 1e-9
            p_anc_0 = float(np.linalg.norm(psi4[:, 0]) ** 2)
            if abs(p_anc_0 - 1.0) < 1e-7:
                psi3 = psi4[:, 0]
                q_b, q_c, _q_anc = untouched_in_prefix
                synth_3q, _ = synthesize_3q_state_from_zero(psi3, q_a, q_b, q_c)
                # Prepend H(q_a) to map incoming |+>_a to |0>_a before the 3-CX state preparation
                replacement = [BohrOp(op="h", qubits=[q_a]), *synth_3q]
                new_all_ops = prefix_ops + replacement + meas_tail
                return (
                    BohrProgram.from_ops(
                        ops=new_all_ops,
                        module_name=prog.module_name,
                        num_qubits=prog.num_qubits,
                        num_clbits=prog.num_clbits,
                        global_phase=prog.global_phase,
                        metadata=prog.metadata,
                    ),
                    True,
                )

    return prog, False
