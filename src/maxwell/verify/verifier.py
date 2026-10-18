"""Maxwell Hardware Verifier enforcing static rules W1 through W9."""

from __future__ import annotations

from dataclasses import dataclass

from maxwell.ir import MaxwellProgram
from maxwell.registry.loader import ChipRecord, load_chip


@dataclass(frozen=True)
class MaxwellViolation:
    """Single hardware constraint violation (W1-W9)."""

    code: str
    message: str
    inst_index: int | None = None

    @property
    def rule(self) -> str:
        return self.code

    def __str__(self) -> str:
        loc = f" (at instruction #{self.inst_index})" if self.inst_index is not None else ""
        return f"[{self.code}]{loc} {self.message}"


class MaxwellVerifyError(ValueError):
    """Exception raised when a MaxwellProgram violates hardware rules W1-W9."""

    def __init__(self, violations: list[MaxwellViolation]) -> None:
        self.violations = violations
        super().__init__("\n".join(str(v) for v in violations))


def verify_maxwell_program(
    program: MaxwellProgram,
    chip: ChipRecord | None = None,
    raise_on_error: bool = True,
) -> list[MaxwellViolation]:
    """Verify a MaxwellProgram against all 9 hardware rules W1-W9."""
    if chip is None:
        chip = load_chip(program.chip)

    violations: list[MaxwellViolation] = []

    # W1: Declare before use & non-empty target header
    if not program.chip:
        violations.append(
            MaxwellViolation("W1", "Target chip declaration is missing.")
        )
    if program.num_qubits <= 0:
        violations.append(
            MaxwellViolation("W1", f"Program must declare at least 1 qubit, got {program.num_qubits}.")
        )

    # W9: Program width vs available physical qubits
    valid_phys = set(chip.get_valid_qubits())
    if program.num_qubits > len(valid_phys):
        violations.append(
            MaxwellViolation(
                "W9",
                f"Program requires {program.num_qubits} qubits, exceeding {len(valid_phys)} "
                f"available physical qubits on '{chip.name}'.",
            )
        )

    # W5: Layout & contiguity contract
    if len(program.initial_layout) != program.num_qubits:
        violations.append(
            MaxwellViolation(
                "W5",
                f"initial_layout length ({len(program.initial_layout)}) != num_qubits ({program.num_qubits}).",
            )
        )
    if len(program.final_layout) != program.num_qubits:
        violations.append(
            MaxwellViolation(
                "W5",
                f"final_layout length ({len(program.final_layout)}) != num_qubits ({program.num_qubits}).",
            )
        )
    if len(set(program.initial_layout)) != len(program.initial_layout):
        violations.append(
            MaxwellViolation("W5", "initial_layout contains duplicate physical qubits.")
        )
    if set(program.initial_layout) != set(program.final_layout):
        violations.append(
            MaxwellViolation(
                "W5",
                "final_layout must be a permutation of the physical qubits in initial_layout.",
            )
        )
    if chip.contiguous_qubits:
        expected_contig = set(range(program.num_qubits))
        used_q = set(program.initial_layout)
        for inst in program.instructions:
            used_q.update(inst.qubits)
        if used_q and not used_q.issubset(expected_contig):
            violations.append(
                MaxwellViolation(
                    "W5",
                    f"Chip '{chip.name}' requires contiguous physical qubits $0..${program.num_qubits - 1}, "
                    f"found {sorted(used_q)}.",
                )
            )

    legal_edges = set(chip.get_coupling_edges())
    basis_implied_gates: dict[str, set[str]] = {
        "zsx": {"rz", "sx", "x", "id"},
        "rx_pi2_rz": {"rz", "rx", "id"},
        "u1q_rz": {"u1q", "rz", "rx", "ry", "id"},
        "prx": {"prx", "r", "rz", "rx", "id"},
        "phased_xz": {"phased_xz", "rz", "id"},
        "gpi": {"gpi", "gpi2", "rz", "id"},
        "zxz": {"rz", "rx", "id"},
        "zyz": {"rz", "ry", "id"},
        "u1q": {"u1q", "rz", "rx", "ry", "id"},
        "r": {"r", "rz", "rx", "ry", "id"},
        "discrete": {"h", "s", "sdg", "t", "tdg", "x", "y", "z", "id"},
        "ising": {"rz", "rx", "rzz", "id"},
    }
    native_gates = (
        set(chip.native_gates)
        | set(chip.secondary_entanglers)
        | basis_implied_gates.get(chip.basis, set())
        | {
            "measure",
            "reset",
            "barrier",
        }
    )
    missing_qubits = set(chip.missing_qubits)
    seen_measure = False

    for idx, inst in enumerate(program.instructions):
        g = inst.gate.lower()

        # W2: Physical qubit & classical bit indices in bounds
        for q in inst.qubits:
            if q < 0 or q >= chip.qubits:
                violations.append(
                    MaxwellViolation(
                        "W2",
                        f"Physical qubit ${q} out of bounds [0, {chip.qubits - 1}] on '{chip.name}'.",
                        idx,
                    )
                )
            if q in missing_qubits:
                violations.append(
                    MaxwellViolation(
                        "W6",
                        f"Physical qubit ${q} is in missing_qubits on '{chip.name}'.",
                        idx,
                    )
                )
        for b in inst.clbits:
            if b < 0 or b >= max(1, program.num_clbits):
                violations.append(
                    MaxwellViolation(
                        "W2",
                        f"Classical bit c[{b}] out of bounds [0, {program.num_clbits - 1}].",
                        idx,
                    )
                )

        # W3: Distinct physical qubit operands
        if len(inst.qubits) > 1 and len(set(inst.qubits)) != len(inst.qubits):
            violations.append(
                MaxwellViolation(
                    "W3",
                    f"Instruction '{g}' has duplicate physical qubit operands {inst.qubits}.",
                    idx,
                )
            )

        # W4 & W6: Mid-circuit measurement & terminal measurement checks
        if g == "measure":
            seen_measure = True
        elif g not in ("barrier", "nop") and seen_measure:
            if not chip.mid_circuit_measure:
                violations.append(
                    MaxwellViolation(
                        "W4",
                        f"Instruction '{g}' follows a measurement, but '{chip.name}' has mid_circuit_measure=False.",
                        idx,
                    )
                )
            if chip.terminal_measure_only:
                violations.append(
                    MaxwellViolation(
                        "W6",
                        f"Instruction '{g}' follows a measurement, violating terminal_measure_only on '{chip.name}'.",
                        idx,
                    )
                )

        # W6: Native gates, reset, coupling topology, directionality, angle range
        if g == "reset" and not chip.reset:
            violations.append(
                MaxwellViolation(
                    "W6",
                    f"Instruction 'reset' is not supported on '{chip.name}' (reset=False).",
                    idx,
                )
            )
        if g not in native_gates:
            violations.append(
                MaxwellViolation(
                    "W6",
                    f"Gate '{g}' is not in native_gates {sorted(chip.native_gates)} of '{chip.name}'.",
                    idx,
                )
            )
        if len(inst.qubits) == 2 and g not in ("barrier",):
            u, v = inst.qubits[0], inst.qubits[1]
            if (u, v) not in legal_edges:
                if chip.directed_2q and (v, u) in legal_edges:
                    violations.append(
                        MaxwellViolation(
                            "W6",
                            f"Directed 2Q gate '{g} ${u}, ${v}' violates directed edge (${v} -> ${u}) on '{chip.name}'.",
                            idx,
                        )
                    )
                else:
                    violations.append(
                        MaxwellViolation(
                            "W6",
                            f"2Q gate '{g} ${u}, ${v}' acts on non-coupled physical pair (${u}, ${v}) on '{chip.name}'.",
                            idx,
                        )
                    )
        if chip.angle_range is not None and inst.params:
            lo, hi = chip.angle_range
            for p_val in inst.params:
                if not (lo - 1e-6 <= p_val <= hi + 1e-6):
                    violations.append(
                        MaxwellViolation(
                            "W6",
                            f"Angle {p_val} in '{g}' outside hardware angle_range [{lo}, {hi}].",
                            idx,
                        )
                    )

        # W7: Feedforward capability check
        if inst.condition_bit is not None and chip.feedforward == "none":
            violations.append(
                MaxwellViolation(
                    "W7",
                    f"Conditional instruction 'if (c[{inst.condition_bit}]) {g}' forbidden on '{chip.name}' (feedforward='none').",
                    idx,
                )
            )

        # W8: Discrete basis check
        if chip.basis == "discrete" and inst.params and g not in ("measure", "reset", "barrier"):
            violations.append(
                MaxwellViolation(
                    "W8",
                    f"Parameterized gate '{g}{inst.params}' forbidden on discrete-basis target '{chip.name}'.",
                    idx,
                )
            )

    # W8: Neutral-atom Rydberg blockade radius R_b check for simultaneous 2Q gates in the same layer
    if (
        chip.modality_physics.rydberg_blockade_radius_um is not None
        and chip.modality_physics.rydberg_blockade_radius_um > 0.0
    ):
        from maxwell.routing.rydberg_scheduler import edges_conflict_rydberg

        layer_edges: dict[int, list[tuple[int, int, int]]] = {}
        for idx, inst in enumerate(program.instructions):
            if (
                inst.layer is not None
                and len(inst.qubits) == 2
                and inst.gate.lower() not in ("barrier",)
            ):
                u, v = inst.qubits[0], inst.qubits[1]
                prev_list = layer_edges.setdefault(inst.layer, [])
                for prev_u, prev_v, prev_idx in prev_list:
                    if edges_conflict_rydberg((u, v), (prev_u, prev_v), chip):
                        violations.append(
                            MaxwellViolation(
                                "W8",
                                f"Simultaneous 2Q gate '{inst.gate} ${u}, ${v}' in layer {inst.layer} "
                                f"violates Rydberg blockade radius R_b={chip.modality_physics.rydberg_blockade_radius_um} um "
                                f"with instruction #{prev_idx} (${prev_u}, ${prev_v}) on '{chip.name}'.",
                                idx,
                            )
                        )
                prev_list.append((u, v, idx))

    if violations and raise_on_error:
        raise MaxwellVerifyError(violations)
    return violations


verify_maxwell = verify_maxwell_program
MaxwellVerificationError = MaxwellVerifyError

