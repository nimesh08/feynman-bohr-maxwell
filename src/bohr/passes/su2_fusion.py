"""Maximal 1-qubit SU(2) run fusion pass."""

from __future__ import annotations

import cmath
import math
from typing import Any

import numpy as np

from bohr.ir import NON_UNITARY_OPS, BohrOp, BohrProgram, gate_matrix_1q

_EPS = 1e-11


def decompose_u2_to_u3(u: np.ndarray) -> tuple[float, float, float, float]:
    """
    Decompose an arbitrary 2x2 unitary `u` into `(theta, phi, lam, global_phase)`
    such that `u == exp(i * global_phase) * U3(theta, phi, lam)` to machine precision.
    """
    det = complex(u[0, 0] * u[1, 1] - u[0, 1] * u[1, 0])
    delta = cmath.phase(det)
    phase_half = cmath.exp(-0.5j * delta)
    v = phase_half * u

    c = min(1.0, abs(v[0, 0]))
    s = min(1.0, abs(v[1, 0]))
    theta = 2.0 * math.atan2(s, c)

    if s <= _EPS:
        alpha0 = cmath.phase(v[0, 0])
        return 0.0, 0.0, -2.0 * alpha0, 0.5 * delta + alpha0
    if c <= _EPS:
        alpha1 = cmath.phase(v[1, 0])
        return math.pi, alpha1, -alpha1, 0.5 * delta

    alpha0 = cmath.phase(v[0, 0])
    alpha1 = cmath.phase(v[1, 0])
    phi = alpha1 - alpha0
    lam = -alpha1 - alpha0
    gp = 0.5 * delta + alpha0
    return theta, phi, lam, gp


def _wrap_pi(angle: float) -> float:
    w = (angle + math.pi) % (2.0 * math.pi) - math.pi
    if abs(w + math.pi) < _EPS:
        return math.pi
    return w


def normalize_angle(angle: float) -> float:
    """Wrap angle into (-pi, pi]."""
    return _wrap_pi(float(angle))


def is_identity_1q(u: np.ndarray | None, tol: float = 1e-8) -> bool:
    """Return True if 2x2 unitary `u` is equal to I_2 up to global phase."""
    if u is None:
        return True
    det = complex(u[0, 0] * u[1, 1] - u[0, 1] * u[1, 0])
    if abs(det) < 1e-12:
        return False
    su = u / cmath.sqrt(det)
    tr = abs(complex(su[0, 0] + su[1, 1]))
    return (tr / 2.0) >= (1.0 - tol)


def extract_zyz_angles(u: np.ndarray) -> tuple[float, float, float]:
    """Return `(theta, phi, lam)` Euler ZYZ angles such that `u ~ Rz(phi) @ Ry(theta) @ Rz(lam)`."""
    theta, phi, lam, _gp = decompose_u2_to_u3(u)
    return theta, phi, lam




def synthesize_1q_op_from_matrix(
    u: np.ndarray, qubit: int, metadata: dict[str, Any] | None = None
) -> tuple[BohrOp | None, float]:
    """
    Convert a 2x2 unitary matrix `u` on `qubit` into a single canonical BohrOp (or None if identity)
    and return `(op_or_none, global_phase_delta)`.
    """
    theta, phi, lam, gp = decompose_u2_to_u3(u)
    meta = dict(metadata) if metadata else {}
    meta.pop("matrix", None)

    if abs(theta) <= _EPS:
        rz_angle = _wrap_pi(phi + lam)
        if abs(rz_angle) <= _EPS:
            return None, gp
        # U3(0, 0, rz_angle) = exp(i * rz_angle / 2) * Rz(rz_angle)
        return (
            BohrOp(op="rz", qubits=[qubit], params=[rz_angle], metadata=meta),
            gp + 0.5 * rz_angle,
        )

    # Check if pure Rx(theta): phi = -pi/2, lam = pi/2
    if abs(_wrap_pi(phi + 0.5 * math.pi)) <= _EPS and abs(_wrap_pi(lam - 0.5 * math.pi)) <= _EPS:
        return BohrOp(op="rx", qubits=[qubit], params=[theta], metadata=meta), gp

    # Check if pure Ry(theta): phi = 0, lam = 0
    if abs(_wrap_pi(phi)) <= _EPS and abs(_wrap_pi(lam)) <= _EPS:
        return BohrOp(op="ry", qubits=[qubit], params=[theta], metadata=meta), gp

    return (
        BohrOp(op="u3", qubits=[qubit], params=[theta, _wrap_pi(phi), _wrap_pi(lam)], metadata=meta),
        gp,
    )


def run_su2_fusion(prog: BohrProgram) -> tuple[BohrProgram, bool]:
    """
    Fuse maximal contiguous runs (length >= 2) of 1-qubit unitary gates on each wire
    into a single canonical 1-qubit gate (`rz`, `rx`, `ry`, or `u3`).
    """
    ops = [op.copy() for op in prog.topological_ops(include_alloc=False)]
    if len(ops) < 2:
        return prog, False

    # Group contiguous 1Q gates per qubit wire between multi-qubit / non-unitary boundaries
    pending_1q: dict[int, list[BohrOp]] = {q: [] for q in range(prog.num_qubits)}
    out_ops: list[BohrOp] = []
    global_phase = prog.global_phase
    changed = False

    def flush_wire(q: int) -> None:
        nonlocal global_phase, changed
        run = pending_1q.get(q, [])
        if not run:
            return
        pending_1q[q] = []
        if len(run) == 1:
            out_ops.append(run[0])
            return
        # Multiply matrices in chronological order: U_total = U_k @ ... @ U_1
        u_tot = np.eye(2, dtype=np.complex128)
        for rop in run:
            u_tot = gate_matrix_1q(rop.op, rop.params, rop.metadata) @ u_tot
        fused_op, gp_delta = synthesize_1q_op_from_matrix(u_tot, q)
        global_phase += gp_delta
        if fused_op is not None:
            out_ops.append(fused_op)
        changed = True

    for op in ops:
        if (
            len(op.qubits) == 1
            and op.op not in NON_UNITARY_OPS
            and not op.metadata.get("condition")
        ):
            pending_1q.setdefault(int(op.qubits[0]), []).append(op)
        else:
            for q in op.qubits:
                flush_wire(int(q))
            out_ops.append(op)

    for q_wire in list(pending_1q.keys()):
        flush_wire(q_wire)

    if not changed:
        return prog, False

    return (
        BohrProgram.from_ops(
            ops=out_ops,
            module_name=prog.module_name,
            num_qubits=prog.num_qubits,
            num_clbits=prog.num_clbits,
            global_phase=global_phase,
            metadata=prog.metadata,
        ),
        True,
    )
