"""Adjoint/inverse gate cancellation pass on the Bohr Linear Quantum SSA DAG."""

from __future__ import annotations

from bohr.ir import NON_UNITARY_OPS, BohrOp, BohrProgram

_ADJOINT_1Q: dict[str, str] = {
    "x": "x",
    "y": "y",
    "z": "z",
    "h": "h",
    "s": "sdg",
    "sdg": "s",
    "t": "tdg",
    "tdg": "t",
    "sx": "sxdg",
    "sxdg": "sx",
}

_DIRECTED_ADJOINT_2Q: dict[str, str] = {
    "cx": "cx",
    "cy": "cy",
    "ch": "ch",
    "ecr": "ecr",
}

_SYMMETRIC_ADJOINT_2Q: dict[str, str] = {
    "cz": "cz",
    "swap": "swap",
    "iswap": "iswap_dg",
    "iswap_dg": "iswap",
    "sqrt_iswap": "sqrt_iswap_dg",
    "sqrt_iswap_dg": "sqrt_iswap",
    "sqrt_swap": "sqrt_swap_dg",
    "sqrt_swap_dg": "sqrt_swap",
}


def _are_inverse_ops(a: BohrOp, b: BohrOp) -> bool:
    if a.op in NON_UNITARY_OPS or b.op in NON_UNITARY_OPS:
        return False
    if a.metadata.get("condition") != b.metadata.get("condition"):
        return False
    if len(a.qubits) != len(b.qubits):
        return False

    if len(a.qubits) == 1:
        if a.qubits[0] != b.qubits[0]:
            return False
        return _ADJOINT_1Q.get(a.op) == b.op

    if len(a.qubits) == 2:
        if a.op in _DIRECTED_ADJOINT_2Q:
            return b.op == _DIRECTED_ADJOINT_2Q[a.op] and a.qubits == b.qubits
        if a.op in _SYMMETRIC_ADJOINT_2Q:
            return b.op == _SYMMETRIC_ADJOINT_2Q[a.op] and set(a.qubits) == set(b.qubits)

    return False


def run_cancel_inverses(prog: BohrProgram) -> tuple[BohrProgram, bool]:
    """Cancel DAG-adjacent inverse 1Q and 2Q gates."""
    ops = prog.topological_ops(include_alloc=False)
    removed: set[int] = set()
    last_op_on_qubit: dict[int, int] = {}
    changed = False

    for idx, op in enumerate(ops):
        if op.op == "barrier" or op.op in NON_UNITARY_OPS:
            for q in op.qubits:
                last_op_on_qubit.pop(q, None)
            continue

        # Check if all qubits of `op` share the exact same last active operation
        prev_indices = {last_op_on_qubit.get(q, -1) for q in op.qubits}
        if len(prev_indices) == 1:
            prev_idx = next(iter(prev_indices))
            if prev_idx >= 0 and prev_idx not in removed:
                prev_op = ops[prev_idx]
                if _are_inverse_ops(prev_op, op):
                    removed.add(prev_idx)
                    removed.add(idx)
                    changed = True
                    # Recompute last_op_on_qubit for affected wires
                    last_op_on_qubit.clear()
                    for k in range(idx):
                        if k in removed:
                            continue
                        kop = ops[k]
                        if kop.op == "barrier" or kop.op in NON_UNITARY_OPS:
                            for q in kop.qubits:
                                last_op_on_qubit.pop(q, None)
                        else:
                            for q in kop.qubits:
                                last_op_on_qubit[q] = k
                    continue

        for q in op.qubits:
            last_op_on_qubit[q] = idx

    if not changed:
        return prog, False

    remaining = [op.copy() for i, op in enumerate(ops) if i not in removed]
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
