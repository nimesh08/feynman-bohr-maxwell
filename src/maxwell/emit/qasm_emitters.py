"""OpenQASM 2.0, 3.0, IBM SamplerV2, AWS Braket Verbatim, and Quantinuum HQS emitters."""

from __future__ import annotations

import math

from maxwell.ir import MaxwellProgram
from maxwell.registry.loader import ChipRecord, load_chip


def _fmt_num(val: float) -> str:
    return f"{val:.10g}"


def _phys_to_reg_index(p: int, program: MaxwellProgram) -> int:
    if p in program.initial_layout:
        return program.initial_layout.index(p)
    return p % max(1, program.num_qubits)


def emit_qasm3(program: MaxwellProgram, chip: ChipRecord | None = None) -> str:
    """Emit portable OpenQASM 3.0 (`stdgates.inc`)."""
    lines = [
        "OPENQASM 3.0;",
        'include "stdgates.inc";',
        f"qubit[{max(1, program.num_qubits)}] q;",
        f"bit[{max(1, program.num_clbits)}] c;",
    ]
    for inst in program.instructions:
        g = inst.gate.lower()
        q_args = [f"q[{_phys_to_reg_index(p, program)}]" for p in inst.qubits]
        prefix = (
            f"if (c[{inst.condition_bit}] == {inst.condition_val}) "
            if inst.condition_bit is not None
            else ""
        )
        if g == "measure":
            b = inst.clbits[0] if inst.clbits else 0
            lines.append(f"c[{b}] = measure {q_args[0]};")
        elif g == "reset":
            lines.append(f"{prefix}reset {q_args[0]};")
        elif g == "barrier":
            lines.append(f"barrier {', '.join(q_args)};")
        elif g in ("prx", "r", "u1q"):
            theta, phi = inst.params[0], inst.params[1]
            lines.append(
                f"{prefix}u3({_fmt_num(theta)}, {_fmt_num(phi - math.pi / 2.0)}, "
                f"{_fmt_num(math.pi / 2.0 - phi)}) {q_args[0]};"
            )
        elif g == "phased_xz":
            x_rad, z_rad, axis_phi = inst.params[0], inst.params[1], inst.params[2]
            lines.append(
                f"{prefix}u3({_fmt_num(x_rad)}, {_fmt_num(z_rad + axis_phi - math.pi / 2.0)}, "
                f"{_fmt_num(math.pi / 2.0 - axis_phi)}) {q_args[0]};"
            )
        elif g == "gpi":
            phi = inst.params[0]
            lines.append(
                f"{prefix}u3({_fmt_num(math.pi)}, {_fmt_num(phi)}, {_fmt_num(-phi)}) {q_args[0]};"
            )
        elif g == "gpi2":
            phi = inst.params[0]
            lines.append(
                f"{prefix}u3({_fmt_num(math.pi / 2.0)}, {_fmt_num(phi - math.pi / 2.0)}, "
                f"{_fmt_num(math.pi / 2.0 - phi)}) {q_args[0]};"
            )
        elif g == "zz":
            theta = inst.params[0] if inst.params else math.pi / 2.0
            lines.append(f"{prefix}rzz({_fmt_num(theta)}) {', '.join(q_args)};")
        else:
            p_str = f"({', '.join(_fmt_num(p) for p in inst.params)})" if inst.params else ""
            lines.append(f"{prefix}{g}{p_str} {', '.join(q_args)};")
    return "\n".join(lines) + "\n"


def emit_qasm2(program: MaxwellProgram, chip: ChipRecord | None = None) -> str:
    """Emit portable OpenQASM 2.0 (`qelib1.inc`)."""
    lines = [
        "OPENQASM 2.0;",
        'include "qelib1.inc";',
        f"qreg q[{max(1, program.num_qubits)}];",
        f"creg c[{max(1, program.num_clbits)}];",
    ]
    for inst in program.instructions:
        g = inst.gate.lower()
        q_args = [f"q[{_phys_to_reg_index(p, program)}]" for p in inst.qubits]
        prefix = (
            f"if (c=={1 << inst.condition_bit if inst.condition_val else 0}) "
            if inst.condition_bit is not None
            else ""
        )
        if g == "measure":
            b = inst.clbits[0] if inst.clbits else 0
            lines.append(f"measure {q_args[0]} -> c[{b}];")
        elif g == "reset":
            lines.append(f"{prefix}reset {q_args[0]};")
        elif g == "barrier":
            lines.append(f"barrier {', '.join(q_args)};")
        elif g in ("prx", "r", "u1q"):
            theta, phi = inst.params[0], inst.params[1]
            lines.append(
                f"{prefix}u3({_fmt_num(theta)}, {_fmt_num(phi - math.pi / 2.0)}, "
                f"{_fmt_num(math.pi / 2.0 - phi)}) {q_args[0]};"
            )
        else:
            p_str = f"({', '.join(_fmt_num(p) for p in inst.params)})" if inst.params else ""
            lines.append(f"{prefix}{g}{p_str} {', '.join(q_args)};")
    return "\n".join(lines) + "\n"


def emit_qasm3_ibm(program: MaxwellProgram, chip: ChipRecord | None = None) -> str:
    """Emit IBM Quantum SamplerV2 physical OpenQASM 3.0 (no stdgates.inc, $p wires)."""
    lines = [
        "OPENQASM 3.0;",
        f"bit[{max(1, program.num_clbits)}] c;",
    ]
    for inst in program.instructions:
        g = inst.gate.lower()
        q_args = [f"${p}" for p in inst.qubits]
        if g == "measure":
            b = inst.clbits[0] if inst.clbits else 0
            lines.append(f"c[{b}] = measure {q_args[0]};")
        elif g == "reset":
            lines.append(f"reset {q_args[0]};")
        elif g == "barrier":
            lines.append(f"barrier {', '.join(q_args)};")
        else:
            p_str = f"({', '.join(_fmt_num(p) for p in inst.params)})" if inst.params else ""
            stmt = f"{g}{p_str} {', '.join(q_args)};"
            if inst.condition_bit is not None:
                lines.append(f"if (c[{inst.condition_bit}] == {inst.condition_val}) {{ {stmt} }}")
            else:
                lines.append(stmt)
    return "\n".join(lines) + "\n"


def emit_qasm3_braket(program: MaxwellProgram, chip: ChipRecord | None = None) -> str:
    """Emit AWS Braket `#pragma braket verbatim` OpenQASM 3.0 (`$1..$N` on IQM, `$0..$K-1` on IonQ)."""
    if chip is None:
        chip = load_chip(program.chip)
    base = chip.index_base

    box_lines: list[str] = []
    meas_pairs: list[tuple[int, str]] = []

    gate_map = {
        "r": "prx",
        "rxx": "xx",
        "rzz": "zz",
        "cx": "cnot",
    }

    for inst in program.instructions:
        g = inst.gate.lower()
        q_args = [f"${p + base}" for p in inst.qubits]
        if g == "measure":
            b = inst.clbits[0] if inst.clbits else 0
            meas_pairs.append((b, f"c[{b}] = measure {q_args[0]};"))
        elif g == "barrier":
            continue
        elif g == "reset":
            box_lines.append(f"  reset {q_args[0]};")
        else:
            bg = gate_map.get(g, g)
            params = list(inst.params)
            if bg == "prx" and len(params) == 2:
                theta, phi = params[0], params[1]
                if theta < 0:
                    theta = -theta
                    phi = phi + math.pi
                two_pi = 2.0 * math.pi
                theta = theta % two_pi
                if abs(theta) < 1e-12 or abs(theta - two_pi) < 1e-12:
                    theta = 0.0
                phi = phi % two_pi
                if abs(phi) < 1e-12 or abs(phi - two_pi) < 1e-12:
                    phi = 0.0
                params = [theta, phi]
            elif bg == "ms" and len(params) == 3:
                theta, phi0, phi1 = params[0], params[1], params[2]
                if theta < 0:
                    theta = -theta
                    phi0 = phi0 + math.pi
                two_pi = 2.0 * math.pi
                phi0 = phi0 % two_pi
                if abs(phi0) < 1e-12 or abs(phi0 - two_pi) < 1e-12:
                    phi0 = 0.0
                phi1 = phi1 % two_pi
                if abs(phi1) < 1e-12 or abs(phi1 - two_pi) < 1e-12:
                    phi1 = 0.0
                params = [phi0, phi1, theta]
            elif bg in ("gpi", "gpi2") and len(params) == 1:
                two_pi = 2.0 * math.pi
                phi = params[0] % two_pi
                if abs(phi) < 1e-12 or abs(phi - two_pi) < 1e-12:
                    phi = 0.0
                params = [phi]
            elif bg == "zz":
                if not params:
                    params = [math.pi / 2.0]
                else:
                    half_pi = math.pi / 2.0
                    params = [max(-half_pi, min(half_pi, float(params[0])))]
            elif bg == "rx" and len(params) == 1:
                angle = float(params[0])
                if abs(abs(angle) - math.pi) < 1e-6:
                    half_pi_str = repr(math.pi / 2.0)
                    box_lines.append(f"  rx({half_pi_str}) {', '.join(q_args)};")
                    box_lines.append(f"  rx({half_pi_str}) {', '.join(q_args)};")
                    continue
                if abs(abs(angle) - (math.pi / 2.0)) < 1e-6:
                    params = [math.copysign(math.pi / 2.0, angle)]
            if bg in ("rx", "zz"):
                p_str = f"({', '.join(repr(float(p)) for p in params)})" if params else ""
            else:
                p_str = f"({', '.join(_fmt_num(p) for p in params)})" if params else ""
            box_lines.append(f"  {bg}{p_str} {', '.join(q_args)};")

    meas_lines = [line for _, line in sorted(meas_pairs, key=lambda item: item[0])]

    lines = [
        "OPENQASM 3.0;",
        f"bit[{max(1, program.num_clbits)}] c;",
        "#pragma braket verbatim",
        "box {",
        *box_lines,
        "}",
        *meas_lines,
    ]
    return "\n".join(lines) + "\n"


def emit_qasm2_hqs(program: MaxwellProgram, chip: ChipRecord | None = None) -> str:
    """Emit Quantinuum HQS OpenQASM 2.0 (`hqslib1.inc`, `U1q`, `rz`, `ZZ`, `rzz`)."""
    lines = [
        "OPENQASM 2.0;",
        'include "hqslib1.inc";',
        f"qreg q[{max(1, program.num_qubits)}];",
        f"creg c[{max(1, program.num_clbits)}];",
    ]
    for inst in program.instructions:
        g = inst.gate.lower()
        q_args = [f"q[{_phys_to_reg_index(p, program)}]" for p in inst.qubits]
        prefix = (
            f"if (c=={1 << inst.condition_bit if inst.condition_val else 0}) "
            if inst.condition_bit is not None
            else ""
        )
        if g == "measure":
            b = inst.clbits[0] if inst.clbits else 0
            lines.append(f"measure {q_args[0]} -> c[{b}];")
        elif g == "reset":
            lines.append(f"{prefix}reset {q_args[0]};")
        elif g == "barrier":
            lines.append(f"barrier {', '.join(q_args)};")
        elif g == "u1q":
            theta, phi = inst.params[0], inst.params[1]
            lines.append(f"{prefix}U1q({_fmt_num(theta)}, {_fmt_num(phi)}) {q_args[0]};")
        elif g == "zz":
            lines.append(f"{prefix}ZZ {q_args[0]}, {q_args[1]};")
        else:
            p_str = f"({', '.join(_fmt_num(p) for p in inst.params)})" if inst.params else ""
            lines.append(f"{prefix}{g}{p_str} {', '.join(q_args)};")
    return "\n".join(lines) + "\n"
