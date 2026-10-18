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
    n_ops = len(ops)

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
