"""Dead-gate elimination before measurement/reset and redundant barrier removal."""

from __future__ import annotations

from bohr.ir import (
    BohrOp,
    BohrProgram,
    _decode_complex_matrix,
    _encode_complex_matrix,
    gate_matrix_1q,
)

_DIAGONAL_1Q_GATES = {"z", "s", "sdg", "t", "tdg", "rz", "p", "u1"}


def run_dead_gate_elim(prog: BohrProgram) -> tuple[BohrProgram, bool]:
    """
    Eliminate:
    1. Identity (`id`) operations and duplicate back-to-back `barrier` operations.
    2. Single-qubit Z-diagonal phase gates immediately preceding `reset` or `measure`
       on the same qubit wire (recording `absorbed_pre_measure_unitary` on `measure`
       so unitary equivalence verification remains exact).
    """
    ops = [op.copy() for op in prog.topological_ops(include_alloc=False)]
    if not ops:
        return prog, False

    removed: set[int] = set()
    changed = False

    # Pass 1: remove id and duplicate consecutive barriers
    prev_barrier_qubits: list[int] | None = None
    for idx, op in enumerate(ops):
        if op.op == "id":
            removed.add(idx)
            changed = True
            continue
        if op.op == "barrier":
            if prev_barrier_qubits is not None and prev_barrier_qubits == op.qubits:
                removed.add(idx)
                changed = True
                continue
            prev_barrier_qubits = list(op.qubits)
        else:
            prev_barrier_qubits = None

    # Pass 2: eliminate 1Q diagonal gates immediately preceding `measure` or `reset` on the same wire
    last_op_on_qubit: dict[int, int] = {}
    for idx, op in enumerate(ops):
        if idx in removed:
            continue
        if op.op in ("measure", "reset") and len(op.qubits) == 1:
            q = op.qubits[0]
            # Walk backward to strip all contiguous 1Q diagonal gates on wire q
            while q in last_op_on_qubit:
                prev_idx = last_op_on_qubit[q]
                if prev_idx in removed:
                    break
                prev_op = ops[prev_idx]
                if (
                    len(prev_op.qubits) == 1
                    and prev_op.op.lower() in _DIAGONAL_1Q_GATES
                    and not prev_op.metadata.get("condition")
                ):
                    removed.add(prev_idx)
                    changed = True
                    if op.op == "measure":
                        m_diag = gate_matrix_1q(prev_op.op, prev_op.params, prev_op.metadata)
                        if "absorbed_pre_measure_unitary" in op.metadata:
                            existing = _decode_complex_matrix(
                                op.metadata["absorbed_pre_measure_unitary"]
                            )
                            # Since prev_op occurred earlier than existing absorbed ops, multiply on right:
                            combined = existing @ m_diag
                        else:
                            combined = m_diag
                        op.metadata["absorbed_pre_measure_unitary"] = _encode_complex_matrix(
                            combined
                        )
                    # Find earlier op on q
                    earlier = -1
                    for k in range(prev_idx - 1, -1, -1):
                        if k not in removed and q in ops[k].qubits:
                            earlier = k
                            break
                    if earlier >= 0:
                        last_op_on_qubit[q] = earlier
                    else:
                        last_op_on_qubit.pop(q, None)
                else:
                    break
        for q in op.qubits:
            last_op_on_qubit[q] = idx

    if not changed:
        return prog, False

    remaining = [op for i, op in enumerate(ops) if i not in removed]
    return (
        BohrProgram.from_ops(
            ops=remaining,
            module_name=prog.module_name,
            num_qubits=prog.num_qubits,
            num_clbits=prog.num_clbits,
            global_phase=prog.global_phase,
            metadata=prog.metadata,
        ),
        True,
    )
