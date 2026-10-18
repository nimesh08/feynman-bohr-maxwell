"""Physical resource accounting and T1/T2/ESP fidelity estimator for Maxwell."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

from maxwell.ir import MaxwellProgram
from maxwell.registry.loader import ChipRecord, load_chip


@dataclass(frozen=True)
class PhysicalMetrics:
    """Comprehensive hardware resource and calibrated fidelity metrics."""

    chip: str
    num_qubits: int
    count_1q_pulse: int
    count_virtual_z: int
    count_2q: int
    two_q_breakdown: dict[str, int] = field(default_factory=dict)
    routed_swaps: int = 0
    fused_swaps: int = 0
    depth: int = 0
    two_q_depth: int = 0
    duration_ns: float = 0.0
    estimated_fidelity: float = 1.0


def compute_physical_metrics(
    program: MaxwellProgram,
    chip: ChipRecord | None = None,
    routed_swaps: int = 0,
    fused_swaps: int = 0,
    virtual_z_count: int = 0,
) -> PhysicalMetrics:
    """Compute exact gate counts, critical-path depth, duration, and ESP + T1/T2 fidelity."""
    if chip is None:
        chip = load_chip(program.chip)

    count_1q_pulse = 0
    count_vz = virtual_z_count
    count_2q = 0
    two_q_breakdown: dict[str, int] = defaultdict(int)

    qubit_layer: dict[int, int] = defaultdict(int)
    qubit_2q_layer: dict[int, int] = defaultdict(int)
    qubit_time_ns: dict[int, float] = defaultdict(float)

    durs = chip.calibration.gate_durations_ns
    dur_1q = float(durs.get("1q", 32.0))
    dur_rz = float(durs.get("rz", 0.0))
    dur_2q = float(durs.get("2q", 68.0))
    dur_meas = float(durs.get("measure", 1000.0))
    dur_reset = float(durs.get("reset", 1200.0))

    log_esp = 0.0
    e1q = min(0.49, max(0.0, chip.calibration.error_1q_median))
    ero = min(0.49, max(0.0, chip.calibration.error_readout_median))

    active_qubits: set[int] = set(program.initial_layout)

    for inst in program.instructions:
        g = inst.gate.lower()
        for q in inst.qubits:
            active_qubits.add(q)

        if g in ("barrier", "nop"):
            continue

        if g == "measure":
            q = inst.qubits[0]
            qubit_layer[q] += 1
            qubit_time_ns[q] += dur_meas
            log_esp += math.log(max(1e-9, 1.0 - ero))
            continue

        if g == "reset":
            q = inst.qubits[0]
            qubit_layer[q] += 1
            qubit_time_ns[q] += dur_reset
            continue

        if len(inst.qubits) == 1:
            q = inst.qubits[0]
            if g == "rz" and chip.virtual_z == "explicit":
                if virtual_z_count == 0:
                    count_vz += 1
                qubit_time_ns[q] += dur_rz
            else:
                count_1q_pulse += 1
                qubit_layer[q] += 1
                qubit_time_ns[q] += dur_1q
                log_esp += math.log(max(1e-9, 1.0 - e1q))
        elif len(inst.qubits) == 2:
            u, v = inst.qubits[0], inst.qubits[1]
            count_2q += 1
            two_q_breakdown[g] += 1
            new_l = max(qubit_layer[u], qubit_layer[v]) + 1
            qubit_layer[u] = new_l
            qubit_layer[v] = new_l
            new_2q_l = max(qubit_2q_layer[u], qubit_2q_layer[v]) + 1
            qubit_2q_layer[u] = new_2q_l
            qubit_2q_layer[v] = new_2q_l
            new_t = max(qubit_time_ns[u], qubit_time_ns[v]) + dur_2q
            qubit_time_ns[u] = new_t
            qubit_time_ns[v] = new_t
            e2q = min(0.49, max(0.0, chip.edge_error_2q(u, v)))
            log_esp += math.log(max(1e-9, 1.0 - e2q))

    depth = max(qubit_layer.values(), default=0)
    two_q_depth = max(qubit_2q_layer.values(), default=0)
    duration_ns = max(qubit_time_ns.values(), default=0.0)

    # Thermal relaxation & dephasing damping across active qubits during gate execution
    t1_ns = max(1.0, chip.calibration.t1_median_us * 1000.0)
    t2_ns = max(1.0, chip.calibration.t2_median_us * 1000.0)
    # Use active gate execution time (excluding terminal readout integration time) for T1/T2 damping
    gate_exec_ns = min(duration_ns, count_2q * dur_2q + count_1q_pulse * dur_1q)
    decoherence_penalty = 0.0
    if gate_exec_ns > 0.0 and len(active_qubits) > 0:
        decoherence_penalty = (gate_exec_ns / (4.0 * t1_ns)) + (gate_exec_ns / (4.0 * t2_ns))

    est_fidelity = math.exp(max(-50.0, log_esp - decoherence_penalty))
    est_fidelity = max(0.0, min(1.0, est_fidelity))

    return PhysicalMetrics(
        chip=chip.name,
        num_qubits=program.num_qubits,
        count_1q_pulse=count_1q_pulse,
        count_virtual_z=count_vz,
        count_2q=count_2q,
        two_q_breakdown=dict(two_q_breakdown),
        routed_swaps=routed_swaps,
        fused_swaps=fused_swaps,
        depth=depth,
        two_q_depth=two_q_depth,
        duration_ns=duration_ns,
        estimated_fidelity=est_fidelity,
    )
