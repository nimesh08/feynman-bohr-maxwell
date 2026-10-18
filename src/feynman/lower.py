"""Lowering pass from Feynman (.fyn) AST to Bohr Linear Quantum SSA IR."""

from __future__ import annotations

import cmath
import math
from typing import Any

import numpy as np

from bohr.ir import BohrOp, BohrProgram, gate_matrix_1q, gate_matrix_2q
from bohr.passes.su2_fusion import synthesize_1q_op_from_matrix
from bohr.passes.su4_consolidate import synthesize_cartan_to_cx_ops
from bohr.qasm_frontend import (
    append_ccx_decomposition,
    append_ccz_decomposition,
    append_cswap_decomposition,
)
from feynman.ast import (
    BarrierStmt,
    ComputeStmt,
    CRegDecl,
    FeynmanProgram,
    ForStmt,
    GateCall,
    GateDecl,
    IfStmt,
    IsingStmt,
    KetDecl,
    MeasureStmt,
    ModifiedStmt,
    Modifier,
    OperatorDecl,
    PrepareStmt,
    QRegDecl,
    ResetStmt,
    RydbergStmt,
    Stmt,
)
from feynman.checker import (
    CheckedContext,
    check_feynman,
    resolve_carg_wires,
    resolve_qarg_wires,
)
from feynman.parser import eval_int_expr, eval_real_expr, parse_feynman


def _matrix_fractional_power(u: np.ndarray, exponent: float) -> np.ndarray:
    """Compute the unitary fractional power `u ** exponent` via eigendecomposition."""
    evals, evecs = np.linalg.eig(u)
    powered_evals = np.array(
        [cmath.exp(1.0j * exponent * cmath.phase(complex(ev))) for ev in evals],
        dtype=np.complex128,
    )
    return np.asarray(
        (evecs * powered_evals[None, :]) @ np.linalg.inv(evecs), dtype=np.complex128
    )


def _invert_single_op(op: BohrOp) -> BohrOp:
    inv = op.copy()
    name = inv.op.lower()
    if name in ("x", "y", "z", "h", "id", "cx", "cz", "cy", "ch", "swap", "ecr"):
        return inv
    swap_map = {
        "s": "sdg",
        "sdg": "s",
        "t": "tdg",
        "tdg": "t",
        "sx": "sxdg",
        "sxdg": "sx",
        "iswap": "iswap_dg",
        "iswap_dg": "iswap",
        "sqrt_iswap": "sqrt_iswap_dg",
        "sqrt_iswap_dg": "sqrt_iswap",
        "sqrt_swap": "sqrt_swap_dg",
        "sqrt_swap_dg": "sqrt_swap",
    }
    if name in swap_map:
        inv.op = swap_map[name]
        return inv
    if name in ("rx", "ry", "rz", "p", "u1", "rxx", "ryy", "rzz", "cp", "crz", "crx", "cry"):
        inv.params = [-float(inv.params[0])]
        return inv
    if name in ("zz", "ms"):
        theta = float(inv.params[0]) if inv.params else (0.5 * math.pi)
        inv.op = "rzz" if name == "zz" else "rxx"
        inv.params = [-theta]
        return inv
    if name in ("u3", "u"):
        th, phi, lam = (float(p) for p in inv.params)
        inv.params = [-th, -lam, -phi]
        return inv
    if name == "u2":
        phi, lam = (float(p) for p in inv.params)
        inv.op = "u3"
        inv.params = [0.5 * math.pi, math.pi - lam, -math.pi - phi]
        return inv
    if len(inv.qubits) == 1:
        m = gate_matrix_1q(inv.op, inv.params, inv.metadata).conj().T
        sop, _ = synthesize_1q_op_from_matrix(m, inv.qubits[0])
        return sop if sop is not None else BohrOp(op="id", qubits=list(inv.qubits))
    raise ValueError(f"Cannot invert operation '{op.op}'")


def invert_bohr_ops(ops: list[BohrOp]) -> list[BohrOp]:
    """Return the exact reverse-order adjoint of a sequence of unitary BohrOps."""
    return [_invert_single_op(op) for op in reversed(ops)]


def _invalidate_ccz_parity(
    ccz_parity: dict[tuple[int, int, int], int] | None,
    wires: list[int],
) -> None:
    """Invalidate any cached CCZ orientation parity overlapping with `wires`."""
    if not ccz_parity:
        return
    wire_set = set(wires)
    stale_keys = [k for k in ccz_parity if wire_set.intersection(k)]
    for k in stale_keys:
        del ccz_parity[k]


def _emit_ctrl_1q_matrix(
    ctrls: list[int],
    target: int,
    u_mat: np.ndarray,
    ccz_parity: dict[tuple[int, int, int], int] | None = None,
) -> tuple[list[BohrOp], float]:
    """Synthesize multi-controlled 1Q unitary `u_mat` on `(ctrls, target)` without ancillas."""
    k = len(ctrls)
    if k == 0:
        op, gp = synthesize_1q_op_from_matrix(u_mat, target)
        return ([op] if op is not None else []), gp

    x_mat = gate_matrix_1q("x")
    z_mat = gate_matrix_1q("z")

    if k == 1:
        c = ctrls[0]
        _invalidate_ccz_parity(ccz_parity, [c, target])
        if np.linalg.norm(u_mat - x_mat) < 1e-10:
            return [BohrOp(op="cx", qubits=[c, target])], 0.0
        if np.linalg.norm(u_mat - z_mat) < 1e-10:
            return [BohrOp(op="cz", qubits=[c, target])], 0.0
        cu4 = np.eye(4, dtype=np.complex128)
        cu4[2:, 2:] = u_mat
        return synthesize_cartan_to_cx_ops(cu4, c, target)

    # Check if u_mat is X or Z up to phase when k == 2 (standard Toffoli / CCZ)
    if k == 2:
        if np.linalg.norm(u_mat - x_mat) < 1e-10:
            _invalidate_ccz_parity(ccz_parity, ctrls + [target])
            tmp = BohrProgram(num_qubits=max(ctrls + [target]) + 1)
            append_ccx_decomposition(tmp, ctrls[0], ctrls[1], target)
            return tmp.topological_ops(include_alloc=False), 0.0
        if np.linalg.norm(u_mat - z_mat) < 1e-10:
            tmp = BohrProgram(num_qubits=max(ctrls + [target]) + 1)
            c0, c1, tgt = ctrls[0], ctrls[1], target
            if ccz_parity is not None:
                q_a, q_b, q_c = sorted((c0, c1, tgt))
                key: tuple[int, int, int] = (q_a, q_b, q_c)
                parity = ccz_parity.get(key, 0)
                ccz_parity[key] = parity ^ 1
                if parity == 1:
                    c0, tgt = tgt, c0
            append_ccz_decomposition(tmp, c0, c1, tgt)
            return tmp.topological_ops(include_alloc=False), 0.0

    _invalidate_ccz_parity(ccz_parity, ctrls + [target])

    # Sleator-Weinfurter recursive decomposition: V^2 = U
    v_mat = _matrix_fractional_power(u_mat, 0.5)
    v_dag = v_mat.conj().T
    last_c = ctrls[-1]
    rem_ctrls = ctrls[:-1]

    ops: list[BohrOp] = []
    gp_total = 0.0

    s1, gp1 = _emit_ctrl_1q_matrix([last_c], target, v_mat)
    ops.extend(s1)
    gp_total += gp1

    s2, gp2 = _emit_ctrl_1q_matrix(rem_ctrls, last_c, x_mat)
    ops.extend(s2)
    gp_total += gp2

    s3, gp3 = _emit_ctrl_1q_matrix([last_c], target, v_dag)
    ops.extend(s3)
    gp_total += gp3

    s4, gp4 = _emit_ctrl_1q_matrix(rem_ctrls, last_c, x_mat)
    ops.extend(s4)
    gp_total += gp4

    s5, gp5 = _emit_ctrl_1q_matrix(rem_ctrls, target, v_mat)
    ops.extend(s5)
    gp_total += gp5

    return ops, gp_total


def _apply_controlled_single_op(
    ctrls: list[int],
    op: BohrOp,
    ccz_parity: dict[tuple[int, int, int], int] | None = None,
) -> tuple[list[BohrOp], float]:
    """Lower `ctrl(k)` applied to a single unitary `BohrOp`."""
    k = len(ctrls)
    name = op.op.lower()
    if len(op.qubits) == 1:
        t = op.qubits[0]
        if k == 1:
            c = ctrls[0]
            _invalidate_ccz_parity(ccz_parity, [c, t])
            if name == "x":
                return [BohrOp(op="cx", qubits=[c, t])], 0.0
            if name == "z":
                return [BohrOp(op="cz", qubits=[c, t])], 0.0
            if name == "y":
                return [BohrOp(op="cy", qubits=[c, t])], 0.0
            if name == "h":
                return [BohrOp(op="ch", qubits=[c, t])], 0.0
            if name == "rz":
                return [BohrOp(op="crz", qubits=[c, t], params=list(op.params))], 0.0
            if name == "rx":
                return [BohrOp(op="crx", qubits=[c, t], params=list(op.params))], 0.0
            if name == "ry":
                return [BohrOp(op="cry", qubits=[c, t], params=list(op.params))], 0.0
            if name in ("p", "u1"):
                return [BohrOp(op="cp", qubits=[c, t], params=list(op.params))], 0.0
            if name == "s":
                return [BohrOp(op="cp", qubits=[c, t], params=[0.5 * math.pi])], 0.0
            if name == "sdg":
                return [BohrOp(op="cp", qubits=[c, t], params=[-0.5 * math.pi])], 0.0
            if name == "t":
                return [BohrOp(op="cp", qubits=[c, t], params=[0.25 * math.pi])], 0.0
            if name == "tdg":
                return [BohrOp(op="cp", qubits=[c, t], params=[-0.25 * math.pi])], 0.0
        u_mat = gate_matrix_1q(op.op, op.params, op.metadata)
        return _emit_ctrl_1q_matrix(ctrls, t, u_mat, ccz_parity=ccz_parity)

    if len(op.qubits) == 2:
        q0, q1 = op.qubits[0], op.qubits[1]
        if name == "cx":
            return _emit_ctrl_1q_matrix(ctrls + [q0], q1, gate_matrix_1q("x"), ccz_parity=ccz_parity)
        if name == "cz":
            return _emit_ctrl_1q_matrix(ctrls + [q0], q1, gate_matrix_1q("z"), ccz_parity=ccz_parity)
        if name == "swap" and k == 1:
            _invalidate_ccz_parity(ccz_parity, ctrls + [q0, q1])
            tmp = BohrProgram(num_qubits=max(ctrls + [q0, q1]) + 1)
            append_cswap_decomposition(tmp, ctrls[0], q0, q1)
            return tmp.topological_ops(include_alloc=False), 0.0
        # Decompose general 2Q op into CX + 1Q and control each op
        u4 = gate_matrix_2q(op.op, op.params, op.metadata)
        sub_ops, _ = synthesize_cartan_to_cx_ops(u4, q0, q1)
        out: list[BohrOp] = []
        gp_tot = 0.0
        for sop in sub_ops:
            c_ops, dgp = _apply_controlled_single_op(ctrls, sop, ccz_parity=ccz_parity)
            out.extend(c_ops)
            gp_tot += dgp
        return out, gp_tot

    raise ValueError(f"Unsupported controlled arity for op '{op.op}'")


def lower_feynman(prog_or_source: FeynmanProgram | str) -> BohrProgram:
    """
    Validate and lower a Feynman `.fyn` AST or source string into a `BohrProgram`
    in Linear Quantum SSA form.
    """
    prog = parse_feynman(prog_or_source) if isinstance(prog_or_source, str) else prog_or_source
    ctx: CheckedContext = check_feynman(prog)

    bohr = BohrProgram(
        module_name=prog.module_name,
        num_qubits=max(1, ctx.num_qubits),
        num_clbits=ctx.num_clbits,
    )
    ccz_parity: dict[tuple[int, int, int], int] = {}

    def lower_stmts_to_ops(
        stmts: list[Stmt],
        env: dict[str, Any],
        local_qmap: dict[str, int] | None = None,
    ) -> tuple[list[BohrOp], float]:
        ops_acc: list[BohrOp] = []
        gp_acc = 0.0

        for stmt in stmts:
            if isinstance(stmt, (QRegDecl, CRegDecl, KetDecl, OperatorDecl, GateDecl)):
                continue

            if isinstance(stmt, ComputeStmt):
                # Automatic Bennett uncomputation: C -> A -> C^dagger
                c_ops, c_gp = lower_stmts_to_ops(stmt.compute_body, env, local_qmap)
                a_ops, a_gp = lower_stmts_to_ops(stmt.action_body, env, local_qmap)
                c_dag_ops = invert_bohr_ops(c_ops)
                ops_acc.extend(c_ops)
                ops_acc.extend(a_ops)
                ops_acc.extend(c_dag_ops)
                gp_acc += a_gp  # c_gp and -c_gp cancel!
                continue

            if isinstance(stmt, ForStmt):
                s_val = eval_int_expr(stmt.start_expr, env)
                e_val = eval_int_expr(stmt.end_expr, env)
                stop = e_val + 1 if stmt.inclusive else e_val
                for it in range(s_val, stop):
                    sub_env = dict(env)
                    sub_env[stmt.var] = it
                    sub_ops, sub_gp = lower_stmts_to_ops(stmt.body, sub_env, local_qmap)
                    ops_acc.extend(sub_ops)
                    gp_acc += sub_gp
                continue

            if isinstance(stmt, IfStmt):
                cbits = resolve_carg_wires(stmt.carg, ctx, env, [])
                cbit = cbits[0] if cbits else 0
                cval = eval_int_expr(stmt.val_expr, env)
                sub_ops, sub_gp = lower_stmts_to_ops(stmt.body, env, local_qmap)
                for sop in sub_ops:
                    sop.metadata["condition"] = {"bit": int(cbit), "value": int(cval)}
                ops_acc.extend(sub_ops)
                gp_acc += sub_gp
                continue

            if isinstance(stmt, ModifiedStmt):
                sub_ops, sub_gp = lower_stmts_to_ops(stmt.body, env, local_qmap)
                sub_ops, sub_gp = _apply_modifiers_to_ops(stmt.modifiers, sub_ops, sub_gp, [], env)
                ops_acc.extend(sub_ops)
                gp_acc += sub_gp
                continue

            if isinstance(stmt, MeasureStmt):
                qwires: list[int] = []
                for qa in stmt.qargs:
                    qwires.extend(resolve_qarg_wires(qa, ctx, env, local_qmap, []))
                _invalidate_ccz_parity(ccz_parity, qwires)
                if stmt.cargs:
                    meas_cbits: list[int] = []
                    for ca in stmt.cargs:
                        meas_cbits.extend(resolve_carg_wires(ca, ctx, env, []))
                else:
                    meas_cbits = list(range(len(qwires)))
                    for c in meas_cbits:
                        bohr.ensure_clbit(c)
                for q, c in zip(qwires, meas_cbits, strict=False):
                    ops_acc.append(BohrOp(op="measure", qubits=[q], clbits=[c]))
                continue

            if isinstance(stmt, ResetStmt):
                qwires = []
                for qa in stmt.qargs:
                    qwires.extend(resolve_qarg_wires(qa, ctx, env, local_qmap, []))
                _invalidate_ccz_parity(ccz_parity, qwires)
                for q in qwires:
                    ops_acc.append(BohrOp(op="reset", qubits=[q]))
                continue

            if isinstance(stmt, BarrierStmt):
                qwires = []
                for qa in stmt.qargs:
                    for w in resolve_qarg_wires(qa, ctx, env, local_qmap, []):
                        if w not in qwires:
                            qwires.append(w)
                if not qwires:
                    qwires = list(range(bohr.num_qubits))
                _invalidate_ccz_parity(ccz_parity, qwires)
                ops_acc.append(BohrOp(op="barrier", qubits=qwires))
                continue

            if isinstance(stmt, PrepareStmt):
                qwires = []
                for qa in stmt.qargs:
                    qwires.extend(resolve_qarg_wires(qa, ctx, env, local_qmap, []))
                vec = ctx.kets[stmt.ket_name]
                if len(qwires) == 1:
                    a0, a1 = complex(vec[0]), complex(vec[1])
                    u2 = np.array([[a0, -a1.conjugate()], [a1, a0.conjugate()]], dtype=np.complex128)
                    pop, pgp = synthesize_1q_op_from_matrix(u2, qwires[0])
                    if pop is not None:
                        ops_acc.append(pop)
                    gp_acc += pgp
                elif len(qwires) == 2:
                    _invalidate_ccz_parity(ccz_parity, qwires)
                    # Complete vec (4,) to 4x4 unitary via QR
                    mat = np.eye(4, dtype=np.complex128)
                    mat[:, 0] = vec
                    q_mat, _ = np.linalg.qr(mat)
                    overlap = np.vdot(q_mat[:, 0], vec)
                    q_mat[:, 0] *= cmath.exp(1.0j * cmath.phase(overlap))
                    pops, pgp = synthesize_cartan_to_cx_ops(q_mat, qwires[0], qwires[1])
                    ops_acc.extend(pops)
                    gp_acc += pgp
                continue

            if isinstance(stmt, IsingStmt):
                steps = int(eval_int_expr(stmt.kwargs_expr.get("steps", stmt.kwargs_expr.get("p", "1")), env))
                gamma = float(eval_real_expr(stmt.kwargs_expr.get("gamma", "0.4"), env))
                beta = float(eval_real_expr(stmt.kwargs_expr.get("beta", "0.3"), env))
                qwires = []
                for qa in stmt.qargs:
                    qwires.extend(resolve_qarg_wires(qa, ctx, env, local_qmap, []))
                if not qwires and stmt.body:
                    # Extract active qubits from body
                    body_ops, _ = lower_stmts_to_ops(stmt.body, env, local_qmap)
                    active_q: list[int] = []
                    for bop in body_ops:
                        for q in bop.qubits:
                            if q not in active_q:
                                active_q.append(q)
                    qwires = active_q
                    _invalidate_ccz_parity(ccz_parity, qwires)
                    for _ in range(steps):
                        ops_acc.extend([op.copy() for op in body_ops])
                        for q in qwires:
                            ops_acc.append(BohrOp(op="rx", qubits=[q], params=[2.0 * beta]))
                else:
                    if not qwires:
                        qwires = list(range(bohr.num_qubits))
                    _invalidate_ccz_parity(ccz_parity, qwires)
                    for _ in range(steps):
                        for idx in range(len(qwires) - 1):
                            ops_acc.append(
                                BohrOp(op="rzz", qubits=[qwires[idx], qwires[idx + 1]], params=[2.0 * gamma])
                            )
                        for q in qwires:
                            ops_acc.append(BohrOp(op="rx", qubits=[q], params=[2.0 * beta]))
                bohr.metadata["ising_problem"] = {
                    "steps": steps,
                    "gamma": gamma,
                    "beta": beta,
                    "qubits": qwires,
                }
                continue

            if isinstance(stmt, RydbergStmt):
                omega = float(eval_real_expr(stmt.kwargs_expr.get("omega", "2.5"), env))
                delta = float(eval_real_expr(stmt.kwargs_expr.get("delta", "0.0"), env))
                phi = float(eval_real_expr(stmt.kwargs_expr.get("phi", "0.0"), env))
                duration = float(
                    eval_real_expr(
                        stmt.kwargs_expr.get("duration_ns", stmt.kwargs_expr.get("duration", "200.0")),
                        env,
                    )
                )
                qwires = []
                for qa in stmt.qargs:
                    qwires.extend(resolve_qarg_wires(qa, ctx, env, local_qmap, []))
                if not qwires:
                    qwires = list(range(bohr.num_qubits))
                _invalidate_ccz_parity(ccz_parity, qwires)
                dt = duration * 1e-3  # rad/us * ns -> rad
                theta_x = omega * dt
                theta_z = -delta * dt
                for q in qwires:
                    if abs(theta_x) > 1e-9:
                        if abs(phi) > 1e-9:
                            ops_acc.append(BohrOp(op="rz", qubits=[q], params=[-phi]))
                        ops_acc.append(BohrOp(op="rx", qubits=[q], params=[theta_x]))
                        if abs(phi) > 1e-9:
                            ops_acc.append(BohrOp(op="rz", qubits=[q], params=[phi]))
                    if abs(theta_z) > 1e-9:
                        ops_acc.append(BohrOp(op="rz", qubits=[q], params=[theta_z]))
                for idx in range(len(qwires) - 1):
                    ops_acc.append(
                        BohrOp(op="rzz", qubits=[qwires[idx], qwires[idx + 1]], params=[0.25 * dt])
                    )
                bohr.metadata["rydberg_schedule"] = {
                    "omega_rad_us": omega,
                    "delta_rad_us": delta,
                    "phi_rad": phi,
                    "duration_ns": duration,
                    "qubits": qwires,
                }
                continue

            if isinstance(stmt, GateCall):
                g_ops, g_gp = _lower_gate_call(stmt, env, local_qmap)
                ops_acc.extend(g_ops)
                gp_acc += g_gp
                continue

        return ops_acc, gp_acc

    def _lower_gate_call(
        stmt: GateCall,
        env: dict[str, Any],
        local_qmap: dict[str, int] | None,
    ) -> tuple[list[BohrOp], float]:
        params = [eval_real_expr(p, env) for p in stmt.params_expr]
        arg_lists = [resolve_qarg_wires(qa, ctx, env, local_qmap, []) for qa in stmt.qargs]

        extra_ctrl = sum(
            eval_int_expr(m.arg_expr or "1", env)
            for m in stmt.modifiers
            if m.kind == "ctrl"
        )

        # Handle broadcast of unmodified 1Q gate over a register slice
        if extra_ctrl == 0 and len(arg_lists) == 1 and len(arg_lists[0]) > 1:
            gname_low = stmt.name.lower()
            if gname_low in ("id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "sxdg", "rx", "ry", "rz", "p", "u1", "u2", "u3", "u"):
                b_ops: list[BohrOp] = []
                b_gp = 0.0
                for w in arg_lists[0]:
                    ops_1, gp_1 = _lower_base_gate(stmt.name, params, [w], env, has_ctrl=False)
                    ops_1, gp_1 = _apply_modifiers_to_ops(stmt.modifiers, ops_1, gp_1, [], env)
                    b_ops.extend(ops_1)
                    b_gp += gp_1
                return b_ops, b_gp

        flat_wires = [w for sub in arg_lists for w in sub]
        ctrls = flat_wires[:extra_ctrl]
        targets = flat_wires[extra_ctrl:]

        base_ops, base_gp = _lower_base_gate(stmt.name, params, targets, env, has_ctrl=extra_ctrl > 0)
        return _apply_modifiers_to_ops(stmt.modifiers, base_ops, base_gp, ctrls, env)

    def _lower_base_gate(
        gname: str,
        params: list[float],
        targets: list[int],
        env: dict[str, Any],
        has_ctrl: bool = False,
    ) -> tuple[list[BohrOp], float]:
        low = gname.lower()
        if low == "ccz" and not has_ctrl:
            return _emit_ctrl_1q_matrix(
                [targets[0], targets[1]],
                targets[2],
                gate_matrix_1q("z"),
                ccz_parity=ccz_parity,
            )
        if gname in ctx.gates:
            gdecl = ctx.gates[gname]
            sub_env = dict(env)
            for pname, pval in zip(gdecl.params, params, strict=False):
                sub_env[pname] = pval
            sub_qmap = dict(zip(gdecl.qubits, targets, strict=False))
            return lower_stmts_to_ops(gdecl.body, sub_env, sub_qmap)
        if not has_ctrl and len(targets) >= 2:
            _invalidate_ccz_parity(ccz_parity, targets)
        if low == "ccz":
            return _emit_ctrl_1q_matrix(
                [targets[0], targets[1]],
                targets[2],
                gate_matrix_1q("z"),
                ccz_parity=None,
            )
        if low in ("cnot", "cx"):
            return [BohrOp(op="cx", qubits=list(targets))], 0.0
        if low in ("ccx", "toffoli"):
            tmp = BohrProgram(num_qubits=max(targets) + 1)
            append_ccx_decomposition(tmp, targets[0], targets[1], targets[2])
            return tmp.topological_ops(include_alloc=False), 0.0
        if low in ("cswap", "fredkin"):
            tmp = BohrProgram(num_qubits=max(targets) + 1)
            append_cswap_decomposition(tmp, targets[0], targets[1], targets[2])
            return tmp.topological_ops(include_alloc=False), 0.0
        if low == "u":
            return [BohrOp(op="u3", qubits=list(targets), params=list(params))], 0.0
        if low == "u1":
            return [BohrOp(op="p", qubits=list(targets), params=list(params))], 0.0
        if gname in ctx.operators:
            mat = ctx.operators[gname]
            if len(targets) == 1:
                op1, gp1 = synthesize_1q_op_from_matrix(mat, targets[0])
                return ([op1] if op1 is not None else []), gp1
            if len(targets) == 2:
                return synthesize_cartan_to_cx_ops(mat, targets[0], targets[1])
        return [BohrOp(op=low, qubits=list(targets), params=list(params))], 0.0

    def _apply_modifiers_to_ops(
        modifiers: list[Modifier],
        ops: list[BohrOp],
        gp: float,
        all_ctrls: list[int],
        env: dict[str, Any],
    ) -> tuple[list[BohrOp], float]:
        cur_ops = list(ops)
        cur_gp = gp
        ctrl_offset = len(all_ctrls)

        # Apply modifiers from right to left (innermost to outermost)
        for mod in reversed(modifiers):
            if mod.kind == "inverse":
                cur_ops = invert_bohr_ops(cur_ops)
                cur_gp = -cur_gp
            elif mod.kind == "pow":
                exp_val = eval_real_expr(mod.arg_expr or "1", env)
                if abs(exp_val) < 1e-12:
                    cur_ops = []
                    cur_gp = 0.0
                elif len(cur_ops) == 1 and cur_ops[0].op in (
                    "rx",
                    "ry",
                    "rz",
                    "p",
                    "rxx",
                    "ryy",
                    "rzz",
                    "cp",
                    "crz",
                    "crx",
                    "cry",
                ):
                    scaled = cur_ops[0].copy()
                    scaled.params = [float(scaled.params[0]) * exp_val]
                    cur_ops = [scaled]
                    cur_gp *= exp_val
                elif abs(exp_val - round(exp_val)) < 1e-9:
                    k_int = int(round(exp_val))
                    if k_int < 0:
                        cur_ops = invert_bohr_ops(cur_ops)
                        cur_gp = -cur_gp
                        k_int = -k_int
                    cur_ops = [op.copy() for _ in range(k_int) for op in cur_ops]
                    cur_gp *= k_int
                elif len(cur_ops) == 1 and len(cur_ops[0].qubits) == 1:
                    m1 = gate_matrix_1q(cur_ops[0].op, cur_ops[0].params, cur_ops[0].metadata)
                    m_pow = _matrix_fractional_power(m1, exp_val)
                    sop, sgp = synthesize_1q_op_from_matrix(m_pow, cur_ops[0].qubits[0])
                    cur_ops = [sop] if sop is not None else []
                    cur_gp = sgp
            elif mod.kind == "ctrl":
                k_ctrl = eval_int_expr(mod.arg_expr or "1", env)
                mod_ctrls = all_ctrls[ctrl_offset - k_ctrl : ctrl_offset]
                ctrl_offset -= k_ctrl
                new_ctrl_ops: list[BohrOp] = []
                for op in cur_ops:
                    c_ops, _ = _apply_controlled_single_op(mod_ctrls, op, ccz_parity=ccz_parity)
                    new_ctrl_ops.extend(c_ops)
                cur_ops = new_ctrl_ops

        return cur_ops, cur_gp

    final_ops, final_gp = lower_stmts_to_ops(prog.statements, env={})
    bohr.global_phase += final_gp
    for op in final_ops:
        bohr.append_op(
            op=op.op,
            qubits=op.qubits,
            params=op.params,
            clbits=op.clbits,
            metadata=op.metadata,
        )
    bohr.verify_linearity()
    return bohr
