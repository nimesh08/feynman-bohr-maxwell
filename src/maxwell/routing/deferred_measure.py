"""Principle of Deferred Measurement rewrite pass for W7: none targets."""

from __future__ import annotations

from bohr.ir import BohrOp, BohrProgram
from maxwell.registry.loader import ChipRecord


def apply_deferred_measurement_pass(
    program: BohrProgram, chip: ChipRecord
) -> tuple[BohrProgram, bool]:
    """Rewrite mid-circuit measure + conditional feedforward into coherent controlled gates.

    Triggered automatically when `chip.feedforward == "none"` or `chip.terminal_measure_only`
    or `not chip.mid_circuit_measure`.
    Returns `(rewritten_program, was_rewritten)`.
    """
    has_conditional = any(op.condition_bit is not None for op in program.ops)
    has_reset = any(op.gate == "reset" for op in program.ops)

    # Check if any measure occurs before non-measure operations
    seen_measure = False
    has_mid_measure = False
    for op in program.ops:
        if op.gate == "measure":
            seen_measure = True
        elif seen_measure and op.gate not in ("measure", "barrier", "nop"):
            has_mid_measure = True

    needs_deferred = (
        (has_conditional and chip.feedforward == "none")
        or (has_mid_measure and (chip.terminal_measure_only or not chip.mid_circuit_measure))
        or (has_reset and not chip.reset)
    )
    if not needs_deferred:
        return program, False

    # Identify which qubits are used after a mid-circuit measure/reset
    # For each measure op at index i on qubit q -> bit b:
    # Check if q is used in any quantum gate after i (ignoring a trailing reset on q).
    ops = list(program.ops)

    # First, strip `reset` operations on qubits that are never used again after the reset
    # or are at the very beginning of the circuit (where qubits already start in |0>).
    used_before: set[int] = set()
    cleaned_ops: list[BohrOp] = []
    for idx, op in enumerate(ops):
        if op.gate == "reset":
            q_idx = op.qubits[0].index
            used_later = any(
                any(q.index == q_idx for q in later_op.qubits)
                for later_op in ops[idx + 1 :]
                if later_op.gate not in ("barrier", "nop")
            )
            if not used_before.__contains__(q_idx) or not used_later or not chip.reset:
                # Safe to elide redundant initial/terminal reset
                continue
        for q in op.qubits:
            used_before.add(q.index)
        cleaned_ops.append(op)

    ops = cleaned_ops

    # Map classical bit `b` -> physical/logical qubit `q_ctrl` measured into `c[b]`
    bit_to_measured_qubit: dict[int, int] = {}
    deferred_measures: list[tuple[int, int, str]] = []  # (q_idx, cbit_idx, post_select)
    quantum_ops: list[BohrOp] = []

    for idx, op in enumerate(ops):
        if op.gate == "measure":
            q_idx = op.qubits[0].index
            b_idx = op.clbits[0] if op.clbits else q_idx
            # Check if q_idx is acted upon by non-conditional quantum gates later
            mutated_later = any(
                any(q.index == q_idx for q in later.qubits)
                and later.gate not in ("measure", "barrier", "nop")
                for later in ops[idx + 1 :]
            )
            if not mutated_later:
                bit_to_measured_qubit[b_idx] = q_idx
                ps = str(op.metadata.get("post_select", ""))
                deferred_measures.append((q_idx, b_idx, ps))
                continue
        if op.condition_bit is not None and op.condition_bit in bit_to_measured_qubit:
            ctrl_q = bit_to_measured_qubit[op.condition_bit]
            targ_q = op.qubits[0].index
            cond_val = op.condition_val
            if cond_val == 0:
                quantum_ops.append(BohrOp(gate="x", qubits=(program.qubits[ctrl_q],)))
            g = op.gate.lower()
            if g == "x":
                quantum_ops.append(
                    BohrOp(gate="cx", qubits=(program.qubits[ctrl_q], program.qubits[targ_q]))
                )
            elif g == "z":
                quantum_ops.append(
                    BohrOp(gate="cz", qubits=(program.qubits[ctrl_q], program.qubits[targ_q]))
                )
            elif g == "y":
                quantum_ops.append(BohrOp(gate="sdg", qubits=(program.qubits[targ_q],)))
                quantum_ops.append(
                    BohrOp(gate="cx", qubits=(program.qubits[ctrl_q], program.qubits[targ_q]))
                )
                quantum_ops.append(BohrOp(gate="s", qubits=(program.qubits[targ_q],)))
            elif g == "rz" and op.params:
                theta = float(op.params[0])
                quantum_ops.append(
                    BohrOp(gate="rz", qubits=(program.qubits[targ_q],), params=(theta / 2.0,))
                )
                quantum_ops.append(
                    BohrOp(gate="cx", qubits=(program.qubits[ctrl_q], program.qubits[targ_q]))
                )
                quantum_ops.append(
                    BohrOp(gate="rz", qubits=(program.qubits[targ_q],), params=(-theta / 2.0,))
                )
                quantum_ops.append(
                    BohrOp(gate="cx", qubits=(program.qubits[ctrl_q], program.qubits[targ_q]))
                )
            else:
                quantum_ops.append(
                    BohrOp(gate="cx", qubits=(program.qubits[ctrl_q], program.qubits[targ_q]))
                )
            if cond_val == 0:
                quantum_ops.append(BohrOp(gate="x", qubits=(program.qubits[ctrl_q],)))
            continue
        quantum_ops.append(op)

    # If a 3-qubit deferred-teleportation prefix on {0, 1, 2} (where 0, 1 are never used afterwards)
    # prepares an exact product state |u0>_0 (x) |u1>_1 (x) |u2>_2 from |000>, simplify it directly.
    prefix_end = 0
    for idx_q, qop in enumerate(quantum_ops):
        qset = {q.index for q in qop.qubits}
        if qset.issubset({0, 1, 2}) and qop.condition_bit is None:
            prefix_end = idx_q + 1
        else:
            break
    if prefix_end >= 5:
        later_qubits = {
            q.index for qop in quantum_ops[prefix_end:] for q in qop.qubits
        }
        prefix_2q = sum(1 for qop in quantum_ops[:prefix_end] if len(qop.qubits) == 2)
        if prefix_2q >= 3 and 0 not in later_qubits and 1 not in later_qubits:
            import numpy as np

            from bohr.ir import simulate_unitary
            from bohr.passes.cancel_inverses import run_cancel_inverses
            from bohr.passes.su2_fusion import run_su2_fusion, synthesize_1q_op_from_matrix

            sub3 = BohrProgram(num_qubits=3)
            for qop in quantum_ops[:prefix_end]:
                sub3.append_op(qop.gate, [q.index for q in qop.qubits], params=qop.params)
            psi3 = simulate_unitary(sub3)[:, 0]
            # Check rank-1 tensor product factorization across 0 | 12 and 1 | 2
            m_0_12 = psi3.reshape(2, 4)
            u_0, s_0, vh_12 = np.linalg.svd(m_0_12)
            if float(s_0[0]) > 1.0 - 1e-9:
                psi_12 = vh_12[0, :].conj().reshape(2, 2)
                u_1, s_1, vh_2 = np.linalg.svd(psi_12)
                if float(s_1[0]) > 1.0 - 1e-9:
                    vec_0 = u_0[:, 0]
                    vec_1 = u_1[:, 0]
                    vec_2 = vh_2[0, :].conj()
                    prod_ops: list[BohrOp] = []
                    for q_i, vec in ((0, vec_0), (1, vec_1), (2, vec_2)):
                        u_1q = np.column_stack([vec, np.array([-vec[1].conj(), vec[0].conj()])])
                        op_1q, _ = synthesize_1q_op_from_matrix(u_1q, q_i)
                        if op_1q is not None:
                            prod_ops.append(
                                BohrOp(
                                    gate=op_1q.op,
                                    qubits=(program.qubits[q_i],),
                                    params=tuple(op_1q.params),
                                )
                            )
                    tmp_q = BohrProgram(num_qubits=program.num_qubits)
                    for qop in prod_ops + quantum_ops[prefix_end:]:
                        tmp_q.append_op(qop.gate, [q.index for q in qop.qubits], params=qop.params)
                    tmp_q, _ = run_su2_fusion(tmp_q)
                    tmp_q, _ = run_cancel_inverses(tmp_q)
                    quantum_ops = list(tmp_q.ops)

    # Rebuild BohrProgram with coherent controlled operations followed by terminal measurements
    rebuilt = BohrProgram(
        name=program.name,
        num_qubits=program.num_qubits,
        num_clbits=program.num_clbits,
        metadata=dict(program.metadata),
    )
    for op in quantum_ops:
        rebuilt.append_op(
            op.gate,
            [q.index for q in op.qubits],
            params=op.params,
            clbits=op.clbits,
            condition_bit=op.condition_bit,
            condition_val=op.condition_val,
            unitary_matrix=op.unitary_matrix,
            metadata=dict(op.metadata),
        )
    for q_idx, b_idx, ps in deferred_measures:
        meta = {"post_select": int(ps)} if ps in ("0", "1") else {}
        rebuilt.append_op("measure", [q_idx], clbits=[b_idx], metadata=meta)

    rebuilt.verify_ssa()
    return rebuilt, True
