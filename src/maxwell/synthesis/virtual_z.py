"""Post-synthesis 1Q fusion and Virtual-Z frame tracking pass."""

from __future__ import annotations

import math

import numpy as np

from bohr.ir import gate_matrix_1q
from bohr.passes.su2_fusion import is_identity_1q, normalize_angle
from maxwell.ir import MaxwellInst
from maxwell.registry.loader import ChipRecord
from maxwell.synthesis.euler_1q import synthesize_1q_unitary

_EPS = 1e-8


def fuse_and_resynthesize_1q_runs(
    instructions: list[MaxwellInst],
    chip: ChipRecord,
) -> list[MaxwellInst]:
    """Collapse contiguous 1Q gates on each physical wire and synthesize into `chip.basis`."""
    n = len(instructions)
    used = [False] * n
    out: list[MaxwellInst] = []

    for i in range(n):
        if used[i]:
            continue
        inst = instructions[i]
        if (
            len(inst.qubits) != 1
            or inst.gate in ("measure", "reset", "barrier", "nop")
            or inst.condition_bit is not None
        ):
            used[i] = True
            out.append(inst)
            continue

        q = inst.qubits[0]
        m0 = gate_matrix_1q(inst.gate, inst.params)
        if m0 is None:
            used[i] = True
            out.append(inst)
            continue

        used[i] = True
        u_acc = m0.copy()

        for j in range(i + 1, n):
            if used[j]:
                continue
            cand = instructions[j]
            if cand.gate == "barrier":
                break
            if q not in cand.qubits:
                continue
            if (
                len(cand.qubits) != 1
                or cand.gate in ("measure", "reset", "nop")
                or cand.condition_bit is not None
            ):
                break
            mj = gate_matrix_1q(cand.gate, cand.params)
            if mj is None:
                break
            u_acc = mj @ u_acc
            used[j] = True

        if not is_identity_1q(u_acc):
            out.extend(synthesize_1q_unitary(u_acc, q, chip.basis))

    return out


def apply_virtual_z_pass(
    instructions: list[MaxwellInst],
    chip: ChipRecord,
) -> tuple[list[MaxwellInst], int]:
    """Apply Virtual-Z frame tracking (`explicit`, `absorbed`, or `none`).

    Returns `(final_instructions, virtual_z_count)`.
    """
    vz_mode = chip.virtual_z

    if vz_mode in ("explicit", "none"):
        # Merge adjacent rz on the same wire, rename prx -> r if AQT
        out: list[MaxwellInst] = []
        vz_count = 0
        for inst in instructions:
            g = inst.gate
            if g == "prx" and "r" in chip.native_gates and "prx" not in chip.native_gates:
                inst = MaxwellInst(
                    gate="r",
                    qubits=inst.qubits,
                    params=inst.params,
                    clbits=inst.clbits,
                    condition_bit=inst.condition_bit,
                    condition_val=inst.condition_val,
                    metadata=dict(inst.metadata),
                )
                g = "r"
            if g == "rz":
                angle = normalize_angle(inst.params[0]) if inst.params else 0.0
                if abs(angle) < _EPS:
                    continue
                vz_count += 1
                inst = MaxwellInst(
                    gate="rz",
                    qubits=inst.qubits,
                    params=(angle,),
                    condition_bit=inst.condition_bit,
                    condition_val=inst.condition_val,
                )
            out.append(inst)
        return out, vz_count

    # `virtual_z: absorbed`: absorb `rz(alpha)` into subsequent `prx`, `gpi`, `gpi2`, `phased_xz`
    frame_z: dict[int, float] = {}
    out = []
    absorbed_count = 0

    def flush_frame(q: int) -> None:
        alpha = normalize_angle(frame_z.get(q, 0.0))
        frame_z[q] = 0.0
        if abs(alpha) < _EPS:
            return
        if "rz" in chip.native_gates:
            out.append(MaxwellInst(gate="rz", qubits=(q,), params=(alpha,)))
        elif chip.basis == "gpi":
            # GPI(alpha/2) * GPI(0) = Rz(alpha)
            out.append(MaxwellInst(gate="gpi", qubits=(q,), params=(0.0,)))
            out.append(
                MaxwellInst(gate="gpi", qubits=(q,), params=(normalize_angle(alpha / 2.0),))
            )
        elif chip.basis == "prx":
            # prx(pi, alpha/2) * prx(pi, 0) = -Rz(alpha)
            gname = "r" if ("r" in chip.native_gates and "prx" not in chip.native_gates) else "prx"
            out.append(MaxwellInst(gate=gname, qubits=(q,), params=(math.pi, 0.0)))
            out.append(
                MaxwellInst(
                    gate=gname,
                    qubits=(q,),
                    params=(math.pi, normalize_angle(alpha / 2.0)),
                )
            )
        elif chip.basis == "phased_xz":
            out.append(MaxwellInst(gate="phased_xz", qubits=(q,), params=(0.0, alpha, 0.0)))
        else:
            out.append(MaxwellInst(gate="rz", qubits=(q,), params=(alpha,)))

    for inst in instructions:
        g = inst.gate
        if inst.condition_bit is not None:
            for q in inst.qubits:
                flush_frame(q)
            out.append(inst)
            continue

        if g == "rz" and len(inst.qubits) == 1:
            q = inst.qubits[0]
            alpha = float(inst.params[0]) if inst.params else 0.0
            frame_z[q] = normalize_angle(frame_z.get(q, 0.0) + alpha)
            absorbed_count += 1
            continue

        if g in ("prx", "r", "u1q") and len(inst.qubits) == 1:
            q = inst.qubits[0]
            alpha = frame_z.get(q, 0.0)
            theta, phi = float(inst.params[0]), float(inst.params[1])
            # prx(theta, phi) * Rz(alpha) = Rz(alpha) * prx(theta, phi - alpha)
            new_phi = normalize_angle(phi - alpha)
            gname = "r" if ("r" in chip.native_gates and "prx" not in chip.native_gates) else g
            out.append(MaxwellInst(gate=gname, qubits=(q,), params=(theta, new_phi)))
            continue

        if g == "gpi2" and len(inst.qubits) == 1:
            q = inst.qubits[0]
            alpha = frame_z.get(q, 0.0)
            phi = float(inst.params[0])
            # GPI2(phi) * Rz(alpha) = Rz(alpha) * GPI2(phi - alpha)
            new_phi = normalize_angle(phi - alpha)
            out.append(MaxwellInst(gate="gpi2", qubits=(q,), params=(new_phi,)))
            continue

        if g == "gpi" and len(inst.qubits) == 1:
            q = inst.qubits[0]
            alpha = frame_z.get(q, 0.0)
            phi = float(inst.params[0])
            # GPI(phi) * Rz(alpha) = GPI(phi - alpha/2) with zero leftover Rz!
            new_phi = normalize_angle(phi - alpha / 2.0)
            frame_z[q] = 0.0
            out.append(MaxwellInst(gate="gpi", qubits=(q,), params=(new_phi,)))
            continue

        if g == "phased_xz" and len(inst.qubits) == 1:
            q = inst.qubits[0]
            alpha = frame_z.get(q, 0.0)
            x_rad, z_rad, axis_phi = (
                float(inst.params[0]),
                float(inst.params[1]),
                float(inst.params[2]),
            )
            # PhasedXZ(x, z, phi) * Rz(alpha) = PhasedXZ(x, z + alpha, phi - alpha)
            frame_z[q] = 0.0
            out.append(
                MaxwellInst(
                    gate="phased_xz",
                    qubits=(q,),
                    params=(
                        x_rad,
                        normalize_angle(z_rad + alpha),
                        normalize_angle(axis_phi - alpha),
                    ),
                )
            )
            continue

        if g in ("cz", "zz", "rzz"):
            # Diagonal 2Q gates commute with Rz(alpha) on both wires!
            out.append(inst)
            continue

        if g == "measure" and (not chip.mid_circuit_measure or chip.terminal_measure_only):
            for fq in sorted(frame_z.keys()):
                flush_frame(fq)
            out.append(inst)
            continue

        # Any other gate (measure, reset, non-diagonal 2Q gate like iswap/syc/rxx/ms):
        # flush virtual-Z frames on its qubits before executing
        for q in inst.qubits:
            flush_frame(q)
        out.append(inst)

    # Flush any remaining virtual-Z frames at the end of the circuit
    for q in sorted(frame_z.keys()):
        flush_frame(q)

    return out, absorbed_count
