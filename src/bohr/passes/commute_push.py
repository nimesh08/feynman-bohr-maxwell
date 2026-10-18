"""Pauli and diagonal commutation push pass through CX/CZ/RZZ/RXX."""

from __future__ import annotations

from bohr.ir import BohrOp, BohrProgram

_Z_AXIS_OPS = {"z", "s", "sdg", "t", "tdg", "rz", "p", "u1"}
_X_AXIS_OPS = {"x", "sx", "sxdg", "rx"}


def _commutes_on_qubit(op1: BohrOp, op2: BohrOp) -> bool:
    """Return True if `op1` and `op2` commute on their shared qubit(s)."""
    shared = set(op1.qubits) & set(op2.qubits)
    if not shared:
        return True
    if op1.metadata.get("condition") or op2.metadata.get("condition"):
        return False

    # 1Q gate commuting with 2Q gate
    if len(op1.qubits) == 1 and len(op2.qubits) == 2:
        q = op1.qubits[0]
        n1 = op1.op.lower()
        n2 = op2.op.lower()
        if n1 in _Z_AXIS_OPS:
            if n2 in ("cz", "rzz", "zz", "cp"):
                return True
            if n2 in ("cx", "crz") and op2.qubits[0] == q:
                return True
        if n1 in _X_AXIS_OPS:
            if n2 in ("rxx", "ms"):
                return True
            if n2 in ("cx", "crx") and op2.qubits[1] == q:
                return True
    return False


def _same_axis_1q(op1: BohrOp, op2: BohrOp) -> bool:
    if len(op1.qubits) != 1 or len(op2.qubits) != 1:
        return False
    if op1.qubits[0] != op2.qubits[0]:
        return False
    n1, n2 = op1.op.lower(), op2.op.lower()
    if n1 in _Z_AXIS_OPS and n2 in _Z_AXIS_OPS:
        return True
    if n1 in _X_AXIS_OPS and n2 in _X_AXIS_OPS:
        return True
    return False


def run_commute_push(prog: BohrProgram) -> tuple[BohrProgram, bool]:
    """
    Push 1Q diagonal (Z-axis) and X-axis gates rightward across commuting 2Q gates
    whenever doing so lands adjacent to another same-axis 1Q gate or allows two
    identical 2Q gates to become adjacent.
    """
    ops = [op.copy() for op in prog.topological_ops(include_alloc=False)]
    n = len(ops)
    changed = False

    i = 0
    while i < n:
        op = ops[i]
        if len(op.qubits) == 1 and (op.op.lower() in _Z_AXIS_OPS or op.op.lower() in _X_AXIS_OPS):
            q = op.qubits[0]
            # Look ahead on wire `q`: can `op` commute past one or more 2Q gates to reach a same-axis 1Q gate
            # or unmask two cancellable/mergeable 2Q gates?
            comm_chain: list[int] = []
            target_found = False
            for j in range(i + 1, n):
                jop = ops[j]
                if q not in jop.qubits:
                    continue
                if _commutes_on_qubit(op, jop):
                    comm_chain.append(j)
                elif _same_axis_1q(op, jop) and comm_chain:
                    target_found = True
                    break
                else:
                    break

            # Also check if op is sitting between two identical/inverse 2Q gates on the same pair
            if not target_found and len(comm_chain) == 1:
                j_after = comm_chain[0]
                # Find the operation on q immediately before i
                j_before = -1
                for k in range(i - 1, -1, -1):
                    if q in ops[k].qubits:
                        j_before = k
                        break
                if j_before >= 0:
                    op_before = ops[j_before]
                    op_after = ops[j_after]
                    if (
                        len(op_before.qubits) == 2
                        and len(op_after.qubits) == 2
                        and op_before.op == op_after.op
                        and set(op_before.qubits) == set(op_after.qubits)
                    ):
                        target_found = True

            if target_found and comm_chain:
                last_comm_idx = comm_chain[-1]
                moved_op = ops.pop(i)
                ops.insert(last_comm_idx, moved_op)
                changed = True
                continue
        i += 1

    if not changed:
        return prog, False

    return (
        BohrProgram.from_ops(
            ops=ops,
            module_name=prog.module_name,
            num_qubits=prog.num_qubits,
            num_clbits=prog.num_clbits,
            global_phase=prog.global_phase,
            metadata=prog.metadata,
        ),
        True,
    )
