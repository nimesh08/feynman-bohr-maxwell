"""Coaxial 1-qubit and 2-qubit rotation folding pass."""

from __future__ import annotations

import math

from bohr.ir import NON_UNITARY_OPS, BohrOp, BohrProgram

_EPS = 1e-11

# Named Z-axis gates expressed as Rz(theta) with global phase offset:
# gate = exp(i * gp) * Rz(theta)
_Z_LIKE_1Q: dict[str, tuple[float, float]] = {
    "z": (math.pi, 0.5 * math.pi),
    "s": (0.5 * math.pi, 0.25 * math.pi),
    "sdg": (-0.5 * math.pi, -0.25 * math.pi),
    "t": (0.25 * math.pi, 0.125 * math.pi),
    "tdg": (-0.25 * math.pi, -0.125 * math.pi),
}

_X_LIKE_1Q: dict[str, tuple[float, float]] = {
    "x": (math.pi, 0.5 * math.pi),
    "sx": (0.5 * math.pi, 0.25 * math.pi),
    "sxdg": (-0.5 * math.pi, -0.25 * math.pi),
}


def _extract_1q_axis_angle(op: BohrOp) -> tuple[str, float, float] | None:
    """Return (axis, theta, global_phase_offset) if `op` is a pure X, Y, or Z rotation."""
    name = op.op.lower()
    if name == "rz" and len(op.params) == 1:
        return ("z", float(op.params[0]), 0.0)
    if name in ("p", "u1") and len(op.params) == 1:
        theta = float(op.params[0])
        return ("z", theta, 0.5 * theta)
    if name in _Z_LIKE_1Q:
        th, gp = _Z_LIKE_1Q[name]
        return ("z", th, gp)
    if name == "rx" and len(op.params) == 1:
        return ("x", float(op.params[0]), 0.0)
    if name in _X_LIKE_1Q:
        th, gp = _X_LIKE_1Q[name]
        return ("x", th, gp)
    if name == "ry" and len(op.params) == 1:
        return ("y", float(op.params[0]), 0.0)
    if name == "y":
        return ("y", math.pi, 0.5 * math.pi)
    return None


def _can_merge_2q(a: BohrOp, b: BohrOp) -> BohrOp | None:
    if len(a.qubits) != 2 or len(b.qubits) != 2:
        return None
    if a.metadata.get("condition") != b.metadata.get("condition"):
        return None
    na, nb = a.op.lower(), b.op.lower()
    if na != nb:
        return None
    if na in ("rzz", "rxx", "ryy", "cp") and set(a.qubits) == set(b.qubits):
        theta = float(a.params[0]) + float(b.params[0])
        merged = a.copy()
        merged.params = [theta]
        return merged
    if na in ("crz", "crx", "cry") and a.qubits == b.qubits:
        theta = float(a.params[0]) + float(b.params[0])
        merged = a.copy()
        merged.params = [theta]
        return merged
    return None


def run_merge_rotations(prog: BohrProgram) -> tuple[BohrProgram, bool]:
    """Merge DAG-adjacent coaxial 1Q and 2Q rotations."""
    ops = [op.copy() for op in prog.topological_ops(include_alloc=False)]
    removed: set[int] = set()
    last_op_on_qubit: dict[int, int] = {}
    global_phase = prog.global_phase
    changed = False

    for idx, op in enumerate(ops):
        if op.op == "barrier" or op.op in NON_UNITARY_OPS:
            for q in op.qubits:
                last_op_on_qubit.pop(q, None)
            continue

        prev_indices = {last_op_on_qubit.get(q, -1) for q in op.qubits}
        if len(prev_indices) == 1:
            prev_idx = next(iter(prev_indices))
            if prev_idx >= 0 and prev_idx not in removed:
                prev_op = ops[prev_idx]
                if len(op.qubits) == 1 and len(prev_op.qubits) == 1:
                    r1 = _extract_1q_axis_angle(prev_op)
                    r2 = _extract_1q_axis_angle(op)
                    if r1 is not None and r2 is not None and r1[0] == r2[0]:
                        axis = r1[0]
                        total_theta = r1[1] + r2[1]
                        global_phase += r1[2] + r2[2]
                        removed.add(prev_idx)
                        ops[idx] = BohrOp(
                            op=f"r{axis}",
                            qubits=list(op.qubits),
                            params=[total_theta],
                            metadata=dict(op.metadata),
                        )
                        last_op_on_qubit[op.qubits[0]] = idx
                        changed = True
                        continue
                elif len(op.qubits) == 2 and len(prev_op.qubits) == 2:
                    merged_2q = _can_merge_2q(prev_op, op)
                    if merged_2q is not None:
                        removed.add(prev_idx)
                        ops[idx] = merged_2q
                        for q in op.qubits:
                            last_op_on_qubit[q] = idx
                        changed = True
                        continue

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
            global_phase=global_phase,
            metadata=prog.metadata,
        ),
        True,
    )
