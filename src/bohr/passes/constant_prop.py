"""Constant angle propagation and zero-angle gate elimination pass."""

from __future__ import annotations

import math

from bohr.ir import BohrOp, BohrProgram

_EPS = 1e-11

_SINGLE_ANGLE_GATES = {
    "rx",
    "ry",
    "rz",
    "p",
    "u1",
    "rxx",
    "ryy",
    "rzz",
    "cp",
    "crz",
    "crx",
    "cry",
}


def _wrap_angle(theta: float, period: float = 4.0 * math.pi) -> float:
    """Wrap angle into (-period/2, period/2]."""
    half = 0.5 * period
    wrapped = (theta + half) % period - half
    if abs(wrapped + half) < _EPS:
        return half
    return wrapped


def run_constant_prop(prog: BohrProgram) -> tuple[BohrProgram, bool]:
    """Fold constant angles and eliminate zero-angle rotations."""
    changed = False
    new_ops: list[BohrOp] = []
    global_phase = prog.global_phase

    for op in prog.topological_ops(include_alloc=False):
        name = op.op.lower()
        if name == "id":
            changed = True
            continue

        if name in _SINGLE_ANGLE_GATES and len(op.params) == 1:
            theta = float(op.params[0])
            period = 2.0 * math.pi if name in ("p", "u1", "cp") else 4.0 * math.pi
            w = _wrap_angle(theta, period)

            if abs(w) < _EPS:
                changed = True
                continue

            if period > 3.0 * math.pi and abs(abs(w) - 2.0 * math.pi) < _EPS:
                # rx/ry/rz/rxx/ryy/rzz(±2*pi) = -I
                if name in ("rx", "ry", "rz", "rxx", "ryy", "rzz"):
                    global_phase += math.pi
                    changed = True
                    continue

            # Normalize into (-pi, pi] adjusting global phase for 2*pi-periodic Bloch rotations
            if name in ("rx", "ry", "rz", "rxx", "ryy", "rzz"):
                if w > math.pi + _EPS:
                    w -= 2.0 * math.pi
                    global_phase += math.pi
                    changed = True
                elif w <= -math.pi - _EPS:
                    w += 2.0 * math.pi
                    global_phase += math.pi
                    changed = True

            if abs(w - theta) > _EPS:
                changed = True
            cp_op = op.copy()
            cp_op.params = [w]
            new_ops.append(cp_op)
            continue

        if name in ("u3", "u") and len(op.params) == 3:
            theta, phi, lam = (float(p) for p in op.params)
            if abs(_wrap_angle(theta, 2.0 * math.pi)) < _EPS and abs(_wrap_angle(phi + lam, 2.0 * math.pi)) < _EPS:
                changed = True
                continue

        new_ops.append(op.copy())

    if not changed:
        return prog, False

    return (
        BohrProgram.from_ops(
            ops=new_ops,
            module_name=prog.module_name,
            num_qubits=prog.num_qubits,
            num_clbits=prog.num_clbits,
            global_phase=global_phase,
            metadata=prog.metadata,
        ),
        True,
    )
