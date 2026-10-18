"""Vendor-specific code emitters: cirq-json, aqt-json, quil, ahs-json, blackbird, bqm-json."""

from __future__ import annotations

import json
import math
from typing import Any

from maxwell.emit.qasm_emitters import (
    emit_qasm2,
    emit_qasm2_hqs,
    emit_qasm3,
    emit_qasm3_braket,
    emit_qasm3_ibm,
)
from maxwell.emit.qir_emitter import emit_qir_adaptive, emit_qir_base
from maxwell.ir import MaxwellProgram
from maxwell.registry.loader import ChipRecord, load_chip


def emit_cirq_json(program: MaxwellProgram, chip: ChipRecord | None = None) -> str:
    """Emit Google Quantum AI `cirq.google.SerializableProgram` JSON (`GridQubit(r, c)`)."""
    if chip is None:
        chip = load_chip(program.chip)

    moments: list[dict[str, Any]] = []
    for inst in program.instructions:
        g = inst.gate.lower()
        if g in ("barrier", "nop"):
            continue
        q_objs = []
        for p in inst.qubits:
            r, c = chip.grid_row_col(p)
            q_objs.append({"cirq_type": "GridQubit", "row": r, "col": c, "id": f"{r}_{c}"})

        if g == "phased_xz":
            x_rad, z_rad, axis_phi = inst.params[0], inst.params[1], inst.params[2]
            gate_dict: dict[str, Any] = {
                "cirq_type": "PhasedXZGate",
                "x_exponent": x_rad / math.pi,
                "z_exponent": z_rad / math.pi,
                "axis_phase_exponent": axis_phi / math.pi,
            }
        elif g == "rz":
            theta = inst.params[0] if inst.params else 0.0
            gate_dict = {"cirq_type": "ZPowGate", "exponent": theta / math.pi, "global_shift": -0.5}
        elif g == "syc":
            gate_dict = {"cirq_type": "SycamoreGate"}
        elif g == "cz":
            gate_dict = {"cirq_type": "CZPowGate", "exponent": 1.0}
        elif g == "sqrt_iswap":
            gate_dict = {"cirq_type": "ISwapPowGate", "exponent": 0.5}
        elif g == "measure":
            b = inst.clbits[0] if inst.clbits else 0
            gate_dict = {"cirq_type": "MeasurementGate", "key": f"c_{b}"}
        elif g == "reset":
            gate_dict = {"cirq_type": "ResetChannel"}
        else:
            gate_dict = {"cirq_type": g.upper(), "params": list(inst.params)}

        moments.append(
            {
                "cirq_type": "Moment",
                "operations": [
                    {
                        "cirq_type": "GateOperation",
                        "gate": gate_dict,
                        "qubits": q_objs,
                    }
                ],
            }
        )

    payload = {
        "cirq_type": "Circuit",
        "device": chip.name,
        "moments": moments,
    }
    return json.dumps(payload, indent=2) + "\n"


def emit_aqt_json(program: MaxwellProgram, chip: ChipRecord | None = None) -> str:
    """Emit AQT Arnica JSON instruction list in pi-units (`R`, `RZ`, `RXX`, `MEASURE`)."""
    ops: list[list[Any]] = []
    has_measure = False
    for inst in program.instructions:
        g = inst.gate.lower()
        if g in ("r", "prx"):
            theta_pi = round(float(inst.params[0]) / math.pi, 10)
            phi_pi = round(float(inst.params[1]) / math.pi, 10)
            ops.append(["R", theta_pi, phi_pi, [int(inst.qubits[0])]])
        elif g == "rz":
            lam_pi = round(float(inst.params[0]) / math.pi, 10)
            ops.append(["RZ", lam_pi, [int(inst.qubits[0])]])
        elif g == "rxx":
            theta_pi = round(float(inst.params[0]) / math.pi, 10)
            ops.append(["RXX", theta_pi, [int(inst.qubits[0]), int(inst.qubits[1])]])
        elif g == "measure":
            has_measure = True
    if has_measure:
        ops.append(["MEASURE"])
    return json.dumps(ops, indent=2) + "\n"


def emit_quil(program: MaxwellProgram, chip: ChipRecord | None = None) -> str:
    """Emit Rigetti Quil physical program (`PRAGMA INITIAL_REWIRING \"NAIVE\"`)."""
    lines = [
        f"DECLARE ro BIT[{max(1, program.num_clbits)}]",
        'PRAGMA INITIAL_REWIRING "NAIVE"',
    ]
    for inst in program.instructions:
        g = inst.gate.lower()
        if g in ("barrier", "nop"):
            continue
        if g == "measure":
            q = inst.qubits[0]
            b = inst.clbits[0] if inst.clbits else 0
            lines.append(f"MEASURE {q} ro[{b}]")
        elif g == "reset":
            lines.append(f"RESET {inst.qubits[0]}")
        else:
            p_str = f"({', '.join(f'{p:.10g}' for p in inst.params)})" if inst.params else ""
            q_str = " ".join(str(q) for q in inst.qubits)
            lines.append(f"{g.upper()}{p_str} {q_str}")
    return "\n".join(lines) + "\n"


def emit_ahs_json(program: MaxwellProgram, chip: ChipRecord | None = None) -> str:
    """Emit QuEra Aquila Analog Hamiltonian Simulation (AHS) JSON payload."""
    if chip is None:
        chip = load_chip(program.chip)

    raw_coords: list[tuple[float, float]] = [
        chip.qubit_coords_um(p) for p in program.initial_layout
    ]
    min_x = min((c[0] for c in raw_coords), default=0.0)
    min_y = min((c[1] for c in raw_coords), default=0.0)

    sites: list[list[str]] = []
    filling: list[int] = []
    for x_um, y_um in raw_coords:
        # Shift to origin and convert um to meters (rounded to 1e-7 m resolution)
        x_m = round((x_um - min_x) * 1e-6, 7)
        y_m = round((y_um - min_y) * 1e-6, 7)
        sites.append([f"{x_m:.7f}", f"{y_m:.7f}"])
        filling.append(1)

    payload = {
        "braketSchemaHeader": {
            "name": "braket.ir.ahs.program",
            "version": "1",
        },
        "setup": {
            "ahs_register": {
                "sites": sites,
                "filling": filling,
            }
        },
        "hamiltonian": {
            "drivingFields": [
                {
                    "amplitude": {
                        "time_series": {
                            "values": ["0.0", "15000000.0", "15000000.0", "0.0"],
                            "times": ["0.0", "0.00000025", "0.00000375", "0.000004"],
                        },
                        "pattern": "uniform",
                    },
                    "phase": {
                        "time_series": {
                            "values": ["0.0", "0.0"],
                            "times": ["0.0", "0.000004"],
                        },
                        "pattern": "uniform",
                    },
                    "detuning": {
                        "time_series": {
                            "values": [
                                "-30000000.0",
                                "-30000000.0",
                                "30000000.0",
                                "30000000.0",
                            ],
                            "times": ["0.0", "0.00000025", "0.00000375", "0.000004"],
                        },
                        "pattern": "uniform",
                    },
                }
            ],
            "localDetuning": [],
        },
    }
    return json.dumps(payload, indent=2) + "\n"



def emit_blackbird(program: MaxwellProgram, chip: ChipRecord | None = None) -> str:
    """Emit Xanadu Photonic Blackbird 1.0 script."""
    if chip is None:
        chip = load_chip(program.chip)
    lines = [
        f"name {program.name or 'maxwell_program'}",
        "version 1.0",
        f"target {chip.name} (shots=1000)",
        "",
    ]
    for inst in program.instructions:
        g = inst.gate.lower()
        if g == "rz":
            theta = inst.params[0] if inst.params else 0.0
            lines.append(f"Rgate({theta:.10g}) | {inst.qubits[0]}")
        elif g in ("rx", "sx", "x"):
            theta = inst.params[0] if inst.params else (math.pi / 2.0 if g == "sx" else math.pi)
            lines.append(f"Dgate({theta:.10g}, 0.0) | {inst.qubits[0]}")
        elif g == "cz":
            lines.append(f"CZgate(1.0) | ({inst.qubits[0]}, {inst.qubits[1]})")
        elif g == "measure":
            lines.append(f"MeasureFock() | {inst.qubits[0]}")
    return "\n".join(lines) + "\n"


def emit_bqm_json(program: MaxwellProgram, chip: ChipRecord | None = None) -> str:
    """Emit D-Wave Dimod Binary Quadratic Model (BQM / Ising) JSON."""
    linear: dict[str, float] = {str(p): 0.0 for p in program.initial_layout}
    quadratic: list[dict[str, Any]] = []

    for inst in program.instructions:
        g = inst.gate.lower()
        if g == "rz" and len(inst.qubits) == 1:
            q_str = str(inst.qubits[0])
            linear[q_str] = linear.get(q_str, 0.0) + (
                float(inst.params[0]) if inst.params else 0.0
            )
        elif g in ("rzz", "cz", "cx") and len(inst.qubits) == 2:
            j_val = float(inst.params[0]) if inst.params else 1.0
            quadratic.append(
                {"u": int(inst.qubits[0]), "v": int(inst.qubits[1]), "bias": j_val}
            )

    payload = {
        "schema": "dwave.bqm.v1",
        "chip": program.chip,
        "variable_type": "SPIN",
        "offset": 0.0,
        "linear": linear,
        "quadratic": quadratic,
    }
    return json.dumps(payload, indent=2) + "\n"


SUPPORTED_DIALECTS: tuple[str, ...] = (
    "mxw",
    "mxw-json",
    "qasm3",
    "qasm2",
    "qasm3-ibm",
    "qasm3-braket",
    "qasm2-hqs",
    "qir-base",
    "qir-adaptive",
    "cirq-json",
    "aqt-json",
    "quil",
    "ahs-json",
    "blackbird",
    "bqm-json",
)


def emit_artifact(
    program: MaxwellProgram,
    dialect: str | None = None,
    chip: ChipRecord | None = None,
) -> str:
    """Dispatch `program` to any of the 15 supported target dialects."""
    if chip is None:
        chip = load_chip(program.chip)
    target_dialect = (dialect or chip.submit.dialect or "mxw").strip().lower()

    if target_dialect == "mxw":
        return program.to_mxw_text()
    if target_dialect == "mxw-json":
        return program.to_json() + "\n"
    if target_dialect == "qasm3":
        return emit_qasm3(program, chip)
    if target_dialect == "qasm2":
        return emit_qasm2(program, chip)
    if target_dialect == "qasm3-ibm":
        return emit_qasm3_ibm(program, chip)
    if target_dialect == "qasm3-braket":
        return emit_qasm3_braket(program, chip)
    if target_dialect == "qasm2-hqs":
        return emit_qasm2_hqs(program, chip)
    if target_dialect == "qir-base":
        return emit_qir_base(program, chip)
    if target_dialect == "qir-adaptive":
        return emit_qir_adaptive(program, chip)
    if target_dialect == "cirq-json":
        return emit_cirq_json(program, chip)
    if target_dialect == "aqt-json":
        return emit_aqt_json(program, chip)
    if target_dialect == "quil":
        return emit_quil(program, chip)
    if target_dialect == "ahs-json":
        return emit_ahs_json(program, chip)
    if target_dialect == "blackbird":
        return emit_blackbird(program, chip)
    if target_dialect == "bqm-json":
        return emit_bqm_json(program, chip)

    raise ValueError(
        f"Unsupported emission dialect '{target_dialect}'. "
        f"Supported dialects: {', '.join(SUPPORTED_DIALECTS)}"
    )
