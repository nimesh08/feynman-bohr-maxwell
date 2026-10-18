"""OpenQASM 2.0 and 3.0 frontend importer into Bohr Linear Quantum SSA IR."""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass

from bohr.ir import BohrProgram


def _eval_angle_expr(expr: str, env: dict[str, float] | None = None) -> float:
    """Safely evaluate an OpenQASM parameter expression (e.g., `pi/2`, `-3*pi/4`)."""
    local_env: dict[str, float] = {"pi": math.pi, "π": math.pi, "tau": 2.0 * math.pi, "e": math.e}
    if env:
        local_env.update(env)

    tree = ast.parse(expr.strip(), mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in local_env:
                return float(local_env[node.id])
            raise ValueError(f"Unknown identifier '{node.id}' in angle expression '{expr}'")
        if isinstance(node, ast.UnaryOp):
            val = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +val
            if isinstance(node.op, ast.USub):
                return -val
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow):
                return float(left**right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id
            args = [_eval(a) for a in node.args]
            funcs = {
                "sin": math.sin,
                "cos": math.cos,
                "tan": math.tan,
                "asin": math.asin,
                "acos": math.acos,
                "atan": math.atan,
                "sqrt": math.sqrt,
                "exp": math.exp,
                "ln": math.log,
            }
            if fn in funcs and len(args) == 1:
                return float(funcs[fn](args[0]))
        raise ValueError(f"Unsupported angle expression '{expr}'")

    return _eval(tree)


@dataclass
class _GateDef:
    name: str
    params: list[str]
    qubits: list[str]
    body_stmts: list[str]


def append_ccx_decomposition(prog: BohrProgram, c0: int, c1: int, target: int) -> None:
    """Append standard exact 6-CX Clifford+T decomposition of Toffoli (CCX)."""
    prog.append_op("h", [target])
    prog.append_op("cx", [c1, target])
    prog.append_op("tdg", [target])
    prog.append_op("cx", [c0, target])
    prog.append_op("t", [target])
    prog.append_op("cx", [c1, target])
    prog.append_op("tdg", [target])
    prog.append_op("cx", [c0, target])
    prog.append_op("t", [c1])
    prog.append_op("t", [target])
    prog.append_op("h", [target])
    prog.append_op("cx", [c0, c1])
    prog.append_op("t", [c0])
    prog.append_op("tdg", [c1])
    prog.append_op("cx", [c0, c1])


def append_ccz_decomposition(prog: BohrProgram, c0: int, c1: int, target: int) -> None:
    """Append exact 6-CX Clifford+T decomposition of CCZ (ctrl(2) z)."""
    prog.append_op("cx", [c1, target])
    prog.append_op("tdg", [target])
    prog.append_op("cx", [c0, target])
    prog.append_op("t", [target])
    prog.append_op("cx", [c1, target])
    prog.append_op("tdg", [target])
    prog.append_op("cx", [c0, target])
    prog.append_op("t", [c1])
    prog.append_op("t", [target])
    prog.append_op("cx", [c0, c1])
    prog.append_op("t", [c0])
    prog.append_op("tdg", [c1])
    prog.append_op("cx", [c0, c1])


def append_cswap_decomposition(prog: BohrProgram, ctrl: int, q1: int, q2: int) -> None:
    """Append Fredkin (CSWAP) decomposition via CX + CCX + CX."""
    prog.append_op("cx", [q2, q1])
    append_ccx_decomposition(prog, ctrl, q1, q2)
    prog.append_op("cx", [q2, q1])


def import_qasm(qasm_text: str, module_name: str = "qasm_module") -> BohrProgram:
    """Import an OpenQASM 2.0 or 3.0 source string into a `BohrProgram`."""
    # Strip line and block comments
    cleaned = re.sub(r"/\*.*?\*/", "", qasm_text, flags=re.DOTALL)
    lines = [re.sub(r"//.*$", "", ln).strip() for ln in cleaned.splitlines()]
    full_text = " ".join(ln for ln in lines if ln)

    # Extract gate definitions: gate name[(params)] qargs { body }
    gate_defs: dict[str, _GateDef] = {}
    gate_pattern = re.compile(
        r"gate\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(([^)]*)\))?\s+([^{]+)\{([^}]*)\}"
    )

    for m in gate_pattern.finditer(full_text):
        gname = m.group(1).strip()
        gparams = [p.strip() for p in (m.group(2) or "").split(",") if p.strip()]
        gqubits = [q.strip() for q in m.group(3).split(",") if q.strip()]
        gbody = [s.strip() for s in m.group(4).split(";") if s.strip()]
        gate_defs[gname] = _GateDef(name=gname, params=gparams, qubits=gqubits, body_stmts=gbody)

    full_text = gate_pattern.sub("", full_text)
    stmts = [s.strip() for s in full_text.split(";") if s.strip()]

    qreg_map: dict[str, list[int]] = {}
    creg_map: dict[str, list[int]] = {}
    next_qubit = 0
    next_clbit = 0

    prog = BohrProgram(module_name=module_name, num_qubits=0, num_clbits=0)

    def resolve_qubit_arg(arg: str, local_qmap: dict[str, int] | None = None) -> list[int]:
        a = arg.strip()
        if local_qmap and a in local_qmap:
            return [local_qmap[a]]
        m_idx = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\[(\d+)\]$", a)
        if m_idx:
            reg, idx = m_idx.group(1), int(m_idx.group(2))
            if reg in qreg_map:
                return [qreg_map[reg][idx]]
            q = idx
            prog.ensure_qubit(q)
            return [q]
        if a in qreg_map:
            return list(qreg_map[a])
        m_phys = re.match(r"^\$(\d+)$", a)
        if m_phys:
            q = int(m_phys.group(1))
            prog.ensure_qubit(q)
            return [q]
        raise ValueError(f"Unknown qubit argument '{arg}'")

    def resolve_clbit_arg(arg: str) -> list[int]:
        a = arg.strip()
        m_idx = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\[(\d+)\]$", a)
        if m_idx:
            reg, idx = m_idx.group(1), int(m_idx.group(2))
            if reg in creg_map:
                return [creg_map[reg][idx]]
            c = idx
            prog.ensure_clbit(c)
            return [c]
        if a in creg_map:
            return list(creg_map[a])
        raise ValueError(f"Unknown classical bit argument '{arg}'")

    def execute_stmt(stmt: str, env: dict[str, float] | None = None, local_qmap: dict[str, int] | None = None) -> None:
        nonlocal next_qubit, next_clbit
        if stmt.upper().startswith("OPENQASM") or stmt.startswith("include "):
            return

        # Qubit declarations
        m_qreg2 = re.match(r"^qreg\s+([A-Za-z_][A-Za-z0-9_]*)\[(\d+)\]$", stmt)
        if m_qreg2:
            name, size = m_qreg2.group(1), int(m_qreg2.group(2))
            indices = list(range(next_qubit, next_qubit + size))
            next_qubit += size
            qreg_map[name] = indices
            for q in indices:
                prog.ensure_qubit(q)
            return

        m_qreg3 = re.match(r"^qubit(?:\[(\d+)\])?\s+([A-Za-z_][A-Za-z0-9_]*)$", stmt)
        if m_qreg3:
            size = int(m_qreg3.group(1)) if m_qreg3.group(1) else 1
            name = m_qreg3.group(2)
            indices = list(range(next_qubit, next_qubit + size))
            next_qubit += size
            qreg_map[name] = indices
            for q in indices:
                prog.ensure_qubit(q)
            return

        # Classical declarations
        m_creg2 = re.match(r"^creg\s+([A-Za-z_][A-Za-z0-9_]*)\[(\d+)\]$", stmt)
        if m_creg2:
            name, size = m_creg2.group(1), int(m_creg2.group(2))
            indices = list(range(next_clbit, next_clbit + size))
            next_clbit += size
            creg_map[name] = indices
            for c in indices:
                prog.ensure_clbit(c)
            return

        m_creg3 = re.match(r"^bit(?:\[(\d+)\])?\s+([A-Za-z_][A-Za-z0-9_]*)$", stmt)
        if m_creg3:
            size = int(m_creg3.group(1)) if m_creg3.group(1) else 1
            name = m_creg3.group(2)
            indices = list(range(next_clbit, next_clbit + size))
            next_clbit += size
            creg_map[name] = indices
            for c in indices:
                prog.ensure_clbit(c)
            return

        # Measure QASM 2: measure q -> c
        m_meas2 = re.match(r"^measure\s+(.+?)\s*->\s*(.+)$", stmt)
        if m_meas2:
            qs = resolve_qubit_arg(m_meas2.group(1), local_qmap)
            cs = resolve_clbit_arg(m_meas2.group(2))
            if len(qs) != len(cs):
                raise ValueError(f"Mismatched register sizes in measure: {stmt}")
            for q, c in zip(qs, cs, strict=False):
                prog.append_op("measure", [q], clbits=[c])
            return

        # Measure QASM 3: c = measure q
        m_meas3 = re.match(r"^(.+?)\s*=\s*measure\s+(.+)$", stmt)
        if m_meas3:
            cs = resolve_clbit_arg(m_meas3.group(1))
            qs = resolve_qubit_arg(m_meas3.group(2), local_qmap)
            if len(qs) != len(cs):
                raise ValueError(f"Mismatched register sizes in measure: {stmt}")
            for q, c in zip(qs, cs, strict=False):
                prog.append_op("measure", [q], clbits=[c])
            return

        # Reset
        m_reset = re.match(r"^reset\s+(.+)$", stmt)
        if m_reset:
            qs = resolve_qubit_arg(m_reset.group(1), local_qmap)
            for q in qs:
                prog.append_op("reset", [q])
            return

        # Barrier
        if stmt.startswith("barrier"):
            rest = stmt[len("barrier") :].strip()
            if not rest:
                qs = list(range(prog.num_qubits))
            else:
                qs = []
                for part in rest.split(","):
                    for q in resolve_qubit_arg(part, local_qmap):
                        if q not in qs:
                            qs.append(q)
            if qs:
                prog.append_op("barrier", qs)
            return

        # Gate call: name[(params)] q0, q1, ...
        m_gate = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(([^)]*)\))?\s+(.+)$", stmt)
        if not m_gate:
            raise ValueError(f"Unrecognized OpenQASM statement: '{stmt}'")

        gname = m_gate.group(1).strip()
        raw_params = [p.strip() for p in (m_gate.group(2) or "").split(",") if p.strip()]
        params = [_eval_angle_expr(p, env) for p in raw_params]
        raw_qargs = [q.strip() for q in m_gate.group(3).split(",") if q.strip()]
        resolved_qlists = [resolve_qubit_arg(qa, local_qmap) for qa in raw_qargs]
        max_len = max(len(ql) for ql in resolved_qlists)

        for idx in range(max_len):
            qtuple = [ql[idx] if len(ql) > 1 else ql[0] for ql in resolved_qlists]
            lower_name = gname.lower()
            if lower_name in ("cx", "cnot", "cx_o0"):
                prog.append_op("cx", qtuple)
            elif lower_name in ("ccx", "toffoli"):
                append_ccx_decomposition(prog, qtuple[0], qtuple[1], qtuple[2])
            elif lower_name == "ccz":
                append_ccz_decomposition(prog, qtuple[0], qtuple[1], qtuple[2])
            elif lower_name in ("cswap", "fredkin"):
                append_cswap_decomposition(prog, qtuple[0], qtuple[1], qtuple[2])
            elif gname in gate_defs:
                gdef = gate_defs[gname]
                sub_env = dict(env or {})
                for pname, pval in zip(gdef.params, params, strict=False):
                    sub_env[pname] = pval
                sub_qmap = dict(zip(gdef.qubits, qtuple, strict=False))
                for bstmt in gdef.body_stmts:
                    execute_stmt(bstmt, sub_env, sub_qmap)
            else:
                if lower_name == "u":
                    lower_name = "u3"
                elif lower_name == "u1":
                    lower_name = "p"
                prog.append_op(lower_name, qtuple, params=params)

    for s in stmts:
        execute_stmt(s)

    prog.verify_linearity()
    return prog


parse_qasm_to_bohr = import_qasm


