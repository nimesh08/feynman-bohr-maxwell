"""Static semantic and unitarity verifier (Rules F1-F6) for Feynman (.fyn)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from feynman.ast import (
    BarrierStmt,
    CArg,
    ComputeStmt,
    CRegDecl,
    FeynmanDiagnostic,
    FeynmanError,
    FeynmanProgram,
    ForStmt,
    GateCall,
    GateDecl,
    IfStmt,
    IsingStmt,
    KetDecl,
    MeasureStmt,
    ModifiedStmt,
    OperatorDecl,
    PrepareStmt,
    QArg,
    QRegDecl,
    ResetStmt,
    RydbergStmt,
    Stmt,
)
from feynman.parser import eval_complex_expr, eval_int_expr, eval_real_expr

# Built-in gate signatures: name -> (num_params, num_qubits)
BUILTIN_GATE_SIGNATURES: dict[str, tuple[int, int]] = {
    "id": (0, 1),
    "x": (0, 1),
    "y": (0, 1),
    "z": (0, 1),
    "h": (0, 1),
    "s": (0, 1),
    "sdg": (0, 1),
    "t": (0, 1),
    "tdg": (0, 1),
    "sx": (0, 1),
    "sxdg": (0, 1),
    "rx": (1, 1),
    "ry": (1, 1),
    "rz": (1, 1),
    "p": (1, 1),
    "u1": (1, 1),
    "u2": (2, 1),
    "u3": (3, 1),
    "u": (3, 1),
    "prx": (2, 1),
    "r": (2, 1),
    "phased_xz": (3, 1),
    "gpi": (1, 1),
    "gpi2": (1, 1),
    "cx": (0, 2),
    "cnot": (0, 2),
    "cz": (0, 2),
    "cy": (0, 2),
    "ch": (0, 2),
    "swap": (0, 2),
    "iswap": (0, 2),
    "iswap_dg": (0, 2),
    "sqrt_iswap": (0, 2),
    "sqrt_iswap_dg": (0, 2),
    "syc": (0, 2),
    "ecr": (0, 2),
    "sqrt_swap": (0, 2),
    "sqrt_swap_dg": (0, 2),
    "zz": (0, 2),
    "ms": (0, 2),
    "rzz": (1, 2),
    "rxx": (1, 2),
    "ryy": (1, 2),
    "cp": (1, 2),
    "crz": (1, 2),
    "crx": (1, 2),
    "cry": (1, 2),
    "ccx": (0, 3),
    "toffoli": (0, 3),
    "ccz": (0, 3),
    "cswap": (0, 3),
    "fredkin": (0, 3),
}


def _is_power_of_two(n: int) -> bool:
    return n >= 2 and (n & (n - 1)) == 0


@dataclass
class CheckedContext:
    """Verified symbol tables produced by `check_feynman`."""

    qregs: dict[str, list[int]] = field(default_factory=dict)
    cregs: dict[str, list[int]] = field(default_factory=dict)
    kets: dict[str, np.ndarray] = field(default_factory=dict)
    operators: dict[str, np.ndarray] = field(default_factory=dict)
    gates: dict[str, GateDecl] = field(default_factory=dict)
    num_qubits: int = 0
    num_clbits: int = 0


def resolve_qarg_wires(
    qarg: QArg,
    ctx: CheckedContext,
    env: dict[str, Any],
    local_qmap: dict[str, int] | None,
    diagnostics: list[FeynmanDiagnostic],
) -> list[int]:
    if local_qmap and qarg.reg in local_qmap:
        if qarg.index_expr is not None:
            diagnostics.append(
                FeynmanDiagnostic(
                    code="F3",
                    message=f"Formal gate qubit parameter '{qarg.reg}' cannot be indexed",
                    span=qarg.span,
                )
            )
            return []
        return [local_qmap[qarg.reg]]

    if qarg.reg not in ctx.qregs:
        diagnostics.append(
            FeynmanDiagnostic(
                code="F3",
                message=f"Undeclared quantum register '{qarg.reg}'",
                span=qarg.span,
            )
        )
        return []

    reg_wires = ctx.qregs[qarg.reg]
    size = len(reg_wires)
    if qarg.index_expr is None:
        return list(reg_wires)

    try:
        start_idx = eval_int_expr(qarg.index_expr, env)
    except Exception as exc:
        diagnostics.append(FeynmanDiagnostic(code="F3", message=str(exc), span=qarg.span))
        return []

    if qarg.end_expr is not None:
        try:
            end_idx = eval_int_expr(qarg.end_expr, env)
        except Exception as exc:
            diagnostics.append(FeynmanDiagnostic(code="F3", message=str(exc), span=qarg.span))
            return []
        if start_idx < 0 or end_idx > size or start_idx > end_idx:
            diagnostics.append(
                FeynmanDiagnostic(
                    code="F3",
                    message=f"Slice {qarg.reg}[{start_idx}..{end_idx}] out of bounds for register of size {size}",
                    span=qarg.span,
                )
            )
            return []
        stop_idx = 2 if (start_idx == 0 and end_idx == 1 and size == 2) else end_idx
        return reg_wires[start_idx:stop_idx]

    if start_idx < 0 or start_idx >= size:
        diagnostics.append(
            FeynmanDiagnostic(
                code="F3",
                message=f"Qubit index {qarg.reg}[{start_idx}] out of bounds for register of size {size}",
                span=qarg.span,
            )
        )
        return []
    return [reg_wires[start_idx]]


def resolve_carg_wires(
    carg: CArg,
    ctx: CheckedContext,
    env: dict[str, Any],
    diagnostics: list[FeynmanDiagnostic],
) -> list[int]:
    if carg.reg not in ctx.cregs:
        diagnostics.append(
            FeynmanDiagnostic(
                code="F3",
                message=f"Undeclared classical register '{carg.reg}'",
                span=carg.span,
            )
        )
        return []
    reg_bits = ctx.cregs[carg.reg]
    size = len(reg_bits)
    if carg.index_expr is None:
        return list(reg_bits)
    try:
        idx = eval_int_expr(carg.index_expr, env)
    except Exception as exc:
        diagnostics.append(FeynmanDiagnostic(code="F3", message=str(exc), span=carg.span))
        return []
    if carg.end_expr is not None:
        try:
            end_idx = eval_int_expr(carg.end_expr, env)
        except Exception as exc:
            diagnostics.append(FeynmanDiagnostic(code="F3", message=str(exc), span=carg.span))
            return []
        if idx < 0 or end_idx > size or idx > end_idx:
            diagnostics.append(
                FeynmanDiagnostic(
                    code="F3",
                    message=f"Slice {carg.reg}[{idx}..{end_idx}] out of bounds for register of size {size}",
                    span=carg.span,
                )
            )
            return []
        stop_idx = 2 if (idx == 0 and end_idx == 1 and size == 2) else end_idx
        return reg_bits[idx:stop_idx]
    if idx < 0 or idx >= size:
        diagnostics.append(
            FeynmanDiagnostic(
                code="F3",
                message=f"Classical bit index {carg.reg}[{idx}] out of bounds for register of size {size}",
                span=carg.span,
            )
        )
        return []
    return [reg_bits[idx]]


def check_feynman(prog: FeynmanProgram) -> CheckedContext:
    """
    Run static verification rules F1-F6 on `prog`.
    Raises `FeynmanError` if any diagnostic is triggered; returns `CheckedContext` otherwise.
    """
    ctx = CheckedContext()
    diagnostics: list[FeynmanDiagnostic] = []

    def check_stmts(
        stmts: list[Stmt],
        env: dict[str, Any],
        local_qmap: dict[str, int] | None = None,
        in_reversible_region: bool = False,
        region_name: str = "",
    ) -> None:
        for stmt in stmts:
            if isinstance(stmt, QRegDecl):
                if stmt.size < 1:
                    diagnostics.append(
                        FeynmanDiagnostic(
                            code="F3",
                            message=f"Quantum register '{stmt.name}' must have size >= 1 (got {stmt.size})",
                            span=stmt.span,
                        )
                    )
                    continue
                if stmt.name in ctx.qregs:
                    diagnostics.append(
                        FeynmanDiagnostic(
                            code="F3",
                            message=f"Duplicate quantum register declaration '{stmt.name}'",
                            span=stmt.span,
                        )
                    )
                    continue
                wires = list(range(ctx.num_qubits, ctx.num_qubits + stmt.size))
                ctx.num_qubits += stmt.size
                ctx.qregs[stmt.name] = wires

            elif isinstance(stmt, CRegDecl):
                if stmt.size < 1:
                    diagnostics.append(
                        FeynmanDiagnostic(
                            code="F3",
                            message=f"Classical register '{stmt.name}' must have size >= 1",
                            span=stmt.span,
                        )
                    )
                    continue
                bits = list(range(ctx.num_clbits, ctx.num_clbits + stmt.size))
                ctx.num_clbits += stmt.size
                ctx.cregs[stmt.name] = bits

            elif isinstance(stmt, KetDecl):
                # Rule F2: Ket vector dimension 2^n and L2 normalization
                dim = len(stmt.amplitudes_expr)
                if not _is_power_of_two(dim):
                    diagnostics.append(
                        FeynmanDiagnostic(
                            code="F2",
                            message=f"Ket '{stmt.name}' has dimension {dim}, which is not a power of 2 (2^n)",
                            span=stmt.span,
                        )
                    )
                    continue
                if stmt.declared_dim is not None and stmt.declared_dim != dim:
                    diagnostics.append(
                        FeynmanDiagnostic(
                            code="F2",
                            message=f"Ket '{stmt.name}' declared dimension {stmt.declared_dim} != actual length {dim}",
                            span=stmt.span,
                        )
                    )
                    continue
                try:
                    vec = np.array([eval_complex_expr(a, env) for a in stmt.amplitudes_expr], dtype=np.complex128)
                except Exception as exc:
                    diagnostics.append(FeynmanDiagnostic(code="F2", message=str(exc), span=stmt.span))
                    continue
                norm = float(np.linalg.norm(vec))
                if abs(norm - 1.0) > 1e-7:
                    diagnostics.append(
                        FeynmanDiagnostic(
                            code="F2",
                            message=f"Ket '{stmt.name}' is not normalized: ||psi||_2 = {norm:.12g} != 1",
                            span=stmt.span,
                        )
                    )
                    continue
                ctx.kets[stmt.name] = vec

            elif isinstance(stmt, OperatorDecl):
                # Rule F1: Square 2^n x 2^n matrix and ||U^dagger U - I||_F < 1e-10
                nrows = len(stmt.rows_expr)
                if not _is_power_of_two(nrows):
                    diagnostics.append(
                        FeynmanDiagnostic(
                            code="F1",
                            message=f"Operator '{stmt.name}' has {nrows} rows, which is not a power of 2 (2^n)",
                            span=stmt.span,
                        )
                    )
                    continue
                if stmt.declared_dim is not None and stmt.declared_dim != nrows:
                    diagnostics.append(
                        FeynmanDiagnostic(
                            code="F1",
                            message=f"Operator '{stmt.name}' declared dimension {stmt.declared_dim} != {nrows}",
                            span=stmt.span,
                        )
                    )
                    continue
                bad_row = False
                for r in stmt.rows_expr:
                    if len(r) != nrows:
                        diagnostics.append(
                            FeynmanDiagnostic(
                                code="F1",
                                message=f"Operator '{stmt.name}' must be square ({nrows}x{nrows}), got row of length {len(r)}",
                                span=stmt.span,
                            )
                        )
                        bad_row = True
                        break
                if bad_row:
                    continue
                try:
                    mat = np.array(
                        [[eval_complex_expr(cell, env) for cell in row] for row in stmt.rows_expr],
                        dtype=np.complex128,
                    )
                except Exception as exc:
                    diagnostics.append(FeynmanDiagnostic(code="F1", message=str(exc), span=stmt.span))
                    continue
                ident = np.eye(nrows, dtype=np.complex128)
                frob_err = float(np.linalg.norm(mat.conj().T @ mat - ident, ord="fro"))
                if frob_err >= 1e-10:
                    diagnostics.append(
                        FeynmanDiagnostic(
                            code="F1",
                            message=(
                                f"Operator '{stmt.name}' violates unitarity: "
                                f"||U^dagger U - I||_F = {frob_err:.3e} >= 1e-10"
                            ),
                            span=stmt.span,
                        )
                    )
                    continue
                ctx.operators[stmt.name] = mat

            elif isinstance(stmt, GateDecl):
                if len(set(stmt.qubits)) != len(stmt.qubits):
                    diagnostics.append(
                        FeynmanDiagnostic(
                            code="F4",
                            message=f"Gate definition '{stmt.name}' has duplicate formal qubit parameters {stmt.qubits}",
                            span=stmt.span,
                        )
                    )
                    continue
                ctx.gates[stmt.name] = stmt
                # Typecheck body with dummy formal environment
                sub_env = dict(env)
                for p in stmt.params:
                    sub_env[p] = 0.5
                sub_qmap = {qname: idx for idx, qname in enumerate(stmt.qubits)}
                check_stmts(
                    stmt.body,
                    sub_env,
                    local_qmap=sub_qmap,
                    in_reversible_region=True,
                    region_name=f"gate '{stmt.name}'",
                )

            elif isinstance(stmt, ComputeStmt):
                # Rule F5: compute block must be strictly reversible (no measure/reset)
                check_stmts(
                    stmt.compute_body,
                    env,
                    local_qmap=local_qmap,
                    in_reversible_region=True,
                    region_name="compute block",
                )
                check_stmts(
                    stmt.action_body,
                    env,
                    local_qmap=local_qmap,
                    in_reversible_region=in_reversible_region,
                    region_name=region_name,
                )

            elif isinstance(stmt, ForStmt):
                try:
                    s_val = eval_int_expr(stmt.start_expr, env)
                    e_val = eval_int_expr(stmt.end_expr, env)
                except Exception as exc:
                    diagnostics.append(FeynmanDiagnostic(code="F3", message=str(exc), span=stmt.span))
                    continue
                stop = e_val + 1 if stmt.inclusive else e_val
                for it in range(s_val, stop):
                    sub_env = dict(env)
                    sub_env[stmt.var] = it
                    check_stmts(
                        stmt.body,
                        sub_env,
                        local_qmap=local_qmap,
                        in_reversible_region=in_reversible_region,
                        region_name=region_name,
                    )

            elif isinstance(stmt, IfStmt):
                if in_reversible_region:
                    diagnostics.append(
                        FeynmanDiagnostic(
                            code="F5",
                            message=f"Classical conditional 'if' is forbidden inside {region_name}",
                            span=stmt.span,
                        )
                    )
                cbits = resolve_carg_wires(stmt.carg, ctx, env, diagnostics)
                if len(cbits) > 1:
                    diagnostics.append(
                        FeynmanDiagnostic(
                            code="F3",
                            message="Conditional 'if' requires a single classical bit operand",
                            span=stmt.carg.span,
                        )
                    )
                try:
                    eval_int_expr(stmt.val_expr, env)
                except Exception as exc:
                    diagnostics.append(FeynmanDiagnostic(code="F3", message=str(exc), span=stmt.span))
                check_stmts(
                    stmt.body,
                    env,
                    local_qmap=local_qmap,
                    in_reversible_region=in_reversible_region,
                    region_name=region_name,
                )

            elif isinstance(stmt, ModifiedStmt):
                for mod in stmt.modifiers:
                    if mod.kind == "ctrl":
                        try:
                            k = eval_int_expr(mod.arg_expr or "1", env)
                            if k < 1:
                                diagnostics.append(
                                    FeynmanDiagnostic(
                                        code="F6",
                                        message=f"ctrl(k) modifier requires k >= 1, got {k}",
                                        span=mod.span,
                                    )
                                )
                        except Exception as exc:
                            diagnostics.append(FeynmanDiagnostic(code="F6", message=str(exc), span=mod.span))
                    elif mod.kind == "pow":
                        if not mod.arg_expr:
                            diagnostics.append(
                                FeynmanDiagnostic(code="F6", message="pow(k) requires an exponent", span=mod.span)
                            )
                        else:
                            try:
                                eval_real_expr(mod.arg_expr, env)
                            except Exception as exc:
                                diagnostics.append(FeynmanDiagnostic(code="F6", message=str(exc), span=mod.span))
                check_stmts(
                    stmt.body,
                    env,
                    local_qmap=local_qmap,
                    in_reversible_region=True,
                    region_name="modified block",
                )

            elif isinstance(stmt, MeasureStmt):
                if in_reversible_region:
                    diagnostics.append(
                        FeynmanDiagnostic(
                            code="F5",
                            message=f"Irreversible 'measure' statement is forbidden inside {region_name}",
                            span=stmt.span,
                        )
                    )
                qwires: list[int] = []
                for qa in stmt.qargs:
                    qwires.extend(resolve_qarg_wires(qa, ctx, env, local_qmap, diagnostics))
                if len(set(qwires)) != len(qwires):
                    diagnostics.append(
                        FeynmanDiagnostic(
                            code="F4",
                            message=f"Duplicate qubit wires in measure statement: {qwires}",
                            span=stmt.span,
                        )
                    )
                if stmt.cargs:
                    meas_cbits: list[int] = []
                    for ca in stmt.cargs:
                        meas_cbits.extend(resolve_carg_wires(ca, ctx, env, diagnostics))
                    if meas_cbits and qwires and len(qwires) != len(meas_cbits):
                        diagnostics.append(
                            FeynmanDiagnostic(
                                code="F6",
                                message=f"Mismatched wire counts in measure: {len(qwires)} qubits vs {len(meas_cbits)} clbits",
                                span=stmt.span,
                            )
                        )

            elif isinstance(stmt, ResetStmt):
                if in_reversible_region:
                    diagnostics.append(
                        FeynmanDiagnostic(
                            code="F5",
                            message=f"Irreversible 'reset' statement is forbidden inside {region_name}",
                            span=stmt.span,
                        )
                    )
                qwires = []
                for qa in stmt.qargs:
                    qwires.extend(resolve_qarg_wires(qa, ctx, env, local_qmap, diagnostics))
                if len(set(qwires)) != len(qwires):
                    diagnostics.append(
                        FeynmanDiagnostic(
                            code="F4",
                            message=f"Duplicate qubit wires in reset statement: {qwires}",
                            span=stmt.span,
                        )
                    )

            elif isinstance(stmt, BarrierStmt):
                for qa in stmt.qargs:
                    resolve_qarg_wires(qa, ctx, env, local_qmap, diagnostics)

            elif isinstance(stmt, PrepareStmt):
                if stmt.ket_name not in ctx.kets:
                    diagnostics.append(
                        FeynmanDiagnostic(
                            code="F2",
                            message=f"Unknown ket '{stmt.ket_name}' in prepare statement",
                            span=stmt.span,
                        )
                    )
                    continue
                qwires = []
                for qa in stmt.qargs:
                    qwires.extend(resolve_qarg_wires(qa, ctx, env, local_qmap, diagnostics))
                if len(set(qwires)) != len(qwires):
                    diagnostics.append(
                        FeynmanDiagnostic(
                            code="F4",
                            message=f"Duplicate qubit wires in prepare statement: {qwires}",
                            span=stmt.span,
                        )
                    )
                expected_dim = 1 << len(qwires)
                actual_dim = ctx.kets[stmt.ket_name].shape[0]
                if expected_dim != actual_dim:
                    diagnostics.append(
                        FeynmanDiagnostic(
                            code="F2",
                            message=(
                                f"Ket '{stmt.ket_name}' has dimension {actual_dim}, which does not match "
                                f"{len(qwires)} target qubit(s) (2^{len(qwires)} = {expected_dim})"
                            ),
                            span=stmt.span,
                        )
                    )

            elif isinstance(stmt, IsingStmt):
                for kw_name, v in stmt.kwargs_expr.items():
                    if kw_name in ("steps", "p"):
                        try:
                            steps = eval_int_expr(v, env)
                            if steps < 1:
                                diagnostics.append(
                                    FeynmanDiagnostic(code="F6", message="ising_minimize steps must be >= 1", span=stmt.span)
                                )
                        except Exception as exc:
                            diagnostics.append(FeynmanDiagnostic(code="F6", message=str(exc), span=stmt.span))
                    elif kw_name in ("gamma", "beta"):
                        try:
                            eval_real_expr(v, env)
                        except Exception as exc:
                            diagnostics.append(FeynmanDiagnostic(code="F6", message=str(exc), span=stmt.span))
                for qa in stmt.qargs:
                    resolve_qarg_wires(qa, ctx, env, local_qmap, diagnostics)
                if stmt.body:
                    check_stmts(stmt.body, env, local_qmap=local_qmap, in_reversible_region=True, region_name="ising_minimize")

            elif isinstance(stmt, RydbergStmt):
                if not stmt.kwargs_expr:
                    diagnostics.append(
                        FeynmanDiagnostic(
                            code="F6",
                            message="rydberg_evolve requires Hamiltonian parameters (e.g. omega, delta, duration)",
                            span=stmt.span,
                        )
                    )
                for _k, v in stmt.kwargs_expr.items():
                    try:
                        eval_real_expr(v, env)
                    except Exception as exc:
                        diagnostics.append(FeynmanDiagnostic(code="F6", message=str(exc), span=stmt.span))
                for qa in stmt.qargs:
                    resolve_qarg_wires(qa, ctx, env, local_qmap, diagnostics)

            elif isinstance(stmt, GateCall):
                # Validate modifiers (F6)
                extra_ctrl = 0
                for mod in stmt.modifiers:
                    if mod.kind == "ctrl":
                        try:
                            k = eval_int_expr(mod.arg_expr or "1", env)
                            if k < 1:
                                diagnostics.append(
                                    FeynmanDiagnostic(
                                        code="F6",
                                        message=f"ctrl(k) requires k >= 1, got {k}",
                                        span=mod.span,
                                    )
                                )
                            else:
                                extra_ctrl += k
                        except Exception as exc:
                            diagnostics.append(FeynmanDiagnostic(code="F6", message=str(exc), span=mod.span))
                    elif mod.kind == "pow":
                        if not mod.arg_expr:
                            diagnostics.append(
                                FeynmanDiagnostic(code="F6", message="pow(k) requires an exponent", span=mod.span)
                            )
                        else:
                            try:
                                eval_real_expr(mod.arg_expr, env)
                            except Exception as exc:
                                diagnostics.append(FeynmanDiagnostic(code="F6", message=str(exc), span=mod.span))

                # Evaluate parameters
                for pexpr in stmt.params_expr:
                    try:
                        eval_real_expr(pexpr, env)
                    except Exception as exc:
                        diagnostics.append(FeynmanDiagnostic(code="F6", message=str(exc), span=stmt.span))

                # Resolve qubit arguments
                arg_lists = [resolve_qarg_wires(qa, ctx, env, local_qmap, diagnostics) for qa in stmt.qargs]
                if any(not al for al in arg_lists):
                    continue

                # Determine base arity and expected params
                gname = stmt.name
                lower_name = gname.lower()
                if lower_name in BUILTIN_GATE_SIGNATURES:
                    exp_params, base_qubits = BUILTIN_GATE_SIGNATURES[lower_name]
                    if lower_name in ("zz", "ms", "rzz", "rxx") and len(stmt.params_expr) in (0, 1):
                        exp_params = len(stmt.params_expr)
                elif gname in ctx.gates:
                    gdecl = ctx.gates[gname]
                    exp_params = len(gdecl.params)
                    base_qubits = len(gdecl.qubits)
                elif gname in ctx.operators:
                    op_mat = ctx.operators[gname]
                    exp_params = 0
                    base_qubits = int(round(np.log2(op_mat.shape[0])))
                else:
                    diagnostics.append(
                        FeynmanDiagnostic(
                            code="F6",
                            message=f"Unknown gate or operator '{gname}'",
                            span=stmt.span,
                        )
                    )
                    continue

                if len(stmt.params_expr) != exp_params:
                    diagnostics.append(
                        FeynmanDiagnostic(
                            code="F6",
                            message=f"Gate '{gname}' expects {exp_params} parameter(s), got {len(stmt.params_expr)}",
                            span=stmt.span,
                        )
                    )

                expected_qubits = base_qubits + extra_ctrl
                # Support either broadcast over single-arg register or flattened wire list
                if len(arg_lists) == 1 and expected_qubits == 1 and len(arg_lists[0]) >= 1:
                    # Broadcast 1Q gate over register slice
                    pass
                else:
                    flat_wires = [w for sub in arg_lists for w in sub]
                    if len(flat_wires) != expected_qubits:
                        diagnostics.append(
                            FeynmanDiagnostic(
                                code="F6",
                                message=(
                                    f"Gate '{gname}' (with +{extra_ctrl} ctrl) expects {expected_qubits} "
                                    f"qubit wire(s), got {len(flat_wires)}"
                                ),
                                span=stmt.span,
                            )
                        )
                    # Rule F4: Linear no-cloning / disjointness check
                    if len(set(flat_wires)) != len(flat_wires):
                        diagnostics.append(
                            FeynmanDiagnostic(
                                code="F4",
                                message=(
                                    f"Linear no-cloning violation in '{gname}': duplicate qubit wire(s) "
                                    f"in arguments {flat_wires}"
                                ),
                                span=stmt.span,
                            )
                        )

    check_stmts(prog.statements, env={})

    if diagnostics:
        raise FeynmanError(diagnostics)

    return ctx
