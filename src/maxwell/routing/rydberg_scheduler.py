"""Rydberg blockade radius R_b conflict-graph coloring scheduler for neutral-atom QPUs."""

from __future__ import annotations

import math

from maxwell.ir import MaxwellInst
from maxwell.registry.loader import ChipRecord


def edges_conflict_rydberg(
    edge1: tuple[int, int],
    edge2: tuple[int, int],
    chip: ChipRecord,
) -> bool:
    """Return True if two 2Q Rydberg gates violate the blockade radius R_b."""
    rb = chip.modality_physics.rydberg_blockade_radius_um
    if rb is None or rb <= 0.0:
        return len(set(edge1).intersection(edge2)) > 0

    for q1 in edge1:
        x1, y1 = chip.qubit_coords_um(q1)
        for q2 in edge2:
            if q1 == q2:
                return True
            x2, y2 = chip.qubit_coords_um(q2)
            dist = math.hypot(x1 - x2, y1 - y2)
            if dist <= rb + 1e-6:
                return True
    return False


def schedule_rydberg_blockade_layers(
    instructions: list[MaxwellInst],
    chip: ChipRecord,
) -> tuple[list[MaxwellInst], int]:
    """Assign blockade-safe execution layers to instructions on neutral-atom targets.

    Returns `(scheduled_instructions, num_rydberg_layers)`.
    """
    rb = chip.modality_physics.rydberg_blockade_radius_um
    if rb is None or rb <= 0.0:
        return instructions, 0

    scheduled: list[MaxwellInst] = []
    current_layer_edges: list[tuple[int, int]] = []
    num_layers = 0

    for inst in instructions:
        if len(inst.qubits) == 2 and inst.gate in ("cz", "cx", "rzz", "zz"):
            edge = (inst.qubits[0], inst.qubits[1])
            if any(edges_conflict_rydberg(edge, prev, chip) for prev in current_layer_edges):
                num_layers += 1
                current_layer_edges = [edge]
            else:
                if not current_layer_edges:
                    num_layers += 1
                current_layer_edges.append(edge)
            inst_cp = inst.copy()
            inst_cp.layer = num_layers - 1
            scheduled.append(inst_cp)
        elif inst.gate in ("measure", "reset", "barrier"):
            current_layer_edges = []
            scheduled.append(inst)
        else:
            scheduled.append(inst)

    return scheduled, num_layers
