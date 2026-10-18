"""Exact branching statevector, mid-circuit feedforward, and noise simulator for Maxwell."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from maxwell.ir import MaxwellProgram, maxwell_gate_matrix_1q, maxwell_gate_matrix_2q
from maxwell.registry.loader import ChipRecord, load_chip
from maxwell_submit.histogram import (
    ExecutionResult,
    SimulationResult,
    canonicalize_histogram,
)

__all__ = ["ExecutionResult", "SimulationResult", "simulate_maxwell_program"]

_X_MAT = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)


def _apply_1q_state(psi: np.ndarray, mat: np.ndarray, wire: int) -> np.ndarray:
    res = np.tensordot(mat, psi, axes=([1], [wire]))
    return np.moveaxis(res, 0, wire)


def _apply_2q_state(psi: np.ndarray, mat4: np.ndarray, w0: int, w1: int) -> np.ndarray:
    t4 = mat4.reshape(2, 2, 2, 2)
    res = np.tensordot(t4, psi, axes=([2, 3], [w0, w1]))
    return np.moveaxis(res, [0, 1], [w0, w1])


def simulate_maxwell_program(
    program: MaxwellProgram,
    manifest: dict[str, Any] | None = None,
    shots: int = 1000,
    noise: bool = False,
    chip: ChipRecord | None = None,
    *,
    noisy: bool = False,
    seed: int = 42,
) -> ExecutionResult:
    """Simulate a physical MaxwellProgram (including mid-circuit measure, reset, and feedforward)."""
    del seed  # Deterministic exact statevector / noise evaluation
    use_noise = bool(noise or noisy)
    if chip is None and program.chip and program.chip != "unknown":
        try:
            chip = load_chip(program.chip)
        except KeyError:
            chip = None

    # Map active physical qubits to contiguous statevector wires 0..N-1
    active_phys: list[int] = list(program.initial_layout)
    for inst in program.instructions:
        for q in inst.qubits:
            if q not in active_phys:
                active_phys.append(q)
    n_wires = max(1, len(active_phys))
    phys_to_wire = {p: i for i, p in enumerate(active_phys)}

    # Special case: Ising / Quantum Annealing Hamiltonian minimization
    if chip is not None and chip.modality == "quantum_annealing":
        return _simulate_ising_annealer(program, manifest or {}, shots, chip)

    # Identify index of last non-measurement quantum operation
    last_quantum_idx = -1
    for idx, inst in enumerate(program.instructions):
        if inst.gate.lower() not in ("measure", "barrier", "nop"):
            last_quantum_idx = idx

    init_psi = np.zeros((2,) * n_wires, dtype=np.complex128)
    init_psi[(0,) * n_wires] = 1.0 + 0.0j
    num_clbits = max(
        1,
        program.num_clbits,
        max((b + 1 for inst in program.instructions for b in inst.clbits), default=1),
    )

    # Each branch is (branch_prob, psi_tensor, clbit_dict)
    branches: list[tuple[float, np.ndarray, dict[int, int]]] = [
        (1.0, init_psi, {b: 0 for b in range(num_clbits)})
    ]
    terminal_measure_map: dict[int, int] = {}  # clbit -> wire
    measured_clbits_ordered: list[int] = []

    for idx, inst in enumerate(program.instructions):
        g = inst.gate.lower()
        if g in ("barrier", "nop"):
            continue

        for b in inst.clbits:
            if b not in measured_clbits_ordered:
                measured_clbits_ordered.append(b)

        # Terminal measurement fast path: defer projection to final vector norm readout
        if g == "measure" and idx > last_quantum_idx and inst.condition_bit is None:
            w = phys_to_wire[inst.qubits[0]]
            b = inst.clbits[0] if inst.clbits else 0
            terminal_measure_map[b] = w
            continue

        new_branches: list[tuple[float, np.ndarray, dict[int, int]]] = []
        for b_prob, psi, c_map in branches:
            if inst.condition_bit is not None:
                if c_map.get(inst.condition_bit, 0) != inst.condition_val:
                    new_branches.append((b_prob, psi, c_map))
                    continue

            if g == "measure":
                w = phys_to_wire[inst.qubits[0]]
                b = inst.clbits[0] if inst.clbits else 0
                sl0: list[slice | int] = [slice(None)] * n_wires
                sl0[w] = 0
                psi0 = np.zeros_like(psi)
                psi0[tuple(sl0)] = psi[tuple(sl0)]
                p0 = float(np.sum(np.abs(psi0) ** 2))

                sl1: list[slice | int] = [slice(None)] * n_wires
                sl1[w] = 1
                psi1 = np.zeros_like(psi)
                psi1[tuple(sl1)] = psi[tuple(sl1)]
                p1 = float(np.sum(np.abs(psi1) ** 2))

                if p0 > 1e-13:
                    c0 = dict(c_map)
                    c0[b] = 0
                    new_branches.append((b_prob * p0, psi0 / np.sqrt(p0), c0))
                if p1 > 1e-13:
                    c1 = dict(c_map)
                    c1[b] = 1
                    new_branches.append((b_prob * p1, psi1 / np.sqrt(p1), c1))
                continue

            if g == "reset":
                w = phys_to_wire[inst.qubits[0]]
                sl0 = [slice(None)] * n_wires
                sl0[w] = 0
                psi0 = np.zeros_like(psi)
                psi0[tuple(sl0)] = psi[tuple(sl0)]
                p0 = float(np.sum(np.abs(psi0) ** 2))

                sl1 = [slice(None)] * n_wires
                sl1[w] = 1
                psi1 = np.zeros_like(psi)
                psi1[tuple(sl1)] = psi[tuple(sl1)]
                p1 = float(np.sum(np.abs(psi1) ** 2))

                if p0 > 1.0 - 1e-12:
                    new_branches.append((b_prob, psi0 / np.sqrt(p0), c_map))
                elif p1 > 1.0 - 1e-12:
                    flipped = _apply_1q_state(psi1 / np.sqrt(p1), _X_MAT, w)
                    new_branches.append((b_prob, flipped, c_map))
                else:
                    if p0 > 1e-13:
                        new_branches.append((b_prob * p0, psi0 / np.sqrt(p0), dict(c_map)))
                    if p1 > 1e-13:
                        flipped = _apply_1q_state(psi1 / np.sqrt(p1), _X_MAT, w)
                        new_branches.append((b_prob * p1, flipped, dict(c_map)))
                continue

            if len(inst.qubits) == 1:
                w = phys_to_wire[inst.qubits[0]]
                m1 = maxwell_gate_matrix_1q(g, list(inst.params))
                psi = _apply_1q_state(psi, m1, w)
                new_branches.append((b_prob, psi, c_map))
            elif len(inst.qubits) == 2:
                w0 = phys_to_wire[inst.qubits[0]]
                w1 = phys_to_wire[inst.qubits[1]]
                m2 = maxwell_gate_matrix_2q(g, list(inst.params))
                psi = _apply_2q_state(psi, m2, w0, w1)
                new_branches.append((b_prob, psi, c_map))
            else:
                new_branches.append((b_prob, psi, c_map))

        branches = new_branches

    if not measured_clbits_ordered:
        measured_clbits_ordered = list(range(program.num_qubits))
        for b_i in measured_clbits_ordered:
            if b_i < n_wires:
                terminal_measure_map[b_i] = b_i
    else:
        measured_clbits_ordered = sorted(measured_clbits_ordered)

    # Aggregate final bitstring probabilities across all branches
    raw_probs: dict[str, float] = defaultdict(float)
    for b_prob, psi, c_map in branches:
        flat_probs = np.abs(psi.reshape(-1)) ** 2
        for basis_idx, p_val in enumerate(flat_probs):
            if p_val <= 1e-14:
                continue
            chars: list[str] = []
            for b in measured_clbits_ordered:
                if b in terminal_measure_map:
                    w = terminal_measure_map[b]
                    bit = (basis_idx >> (n_wires - 1 - w)) & 1
                    chars.append("1" if bit else "0")
                else:
                    chars.append("1" if c_map.get(b, 0) else "0")
            bitstr = "".join(chars)
            raw_probs[bitstr] += float(b_prob * p_val)

    fid = 1.0
    if manifest and "metrics" in manifest:
        fid = float(manifest["metrics"].get("estimated_fidelity", 1.0))
    elif "metrics" in program.metadata:
        fid = float(program.metadata["metrics"].get("estimated_fidelity", 1.0))
    elif use_noise:
        fid = 0.92

    # Apply calibrated hardware noise damping if requested
    if use_noise and raw_probs:
        noise_fid = min(fid, 0.98) if fid >= 0.999999 else fid
        n_bits = len(next(iter(raw_probs.keys())))
        uniform_p = 1.0 / (1 << n_bits)
        noisy_probs: dict[str, float] = {}
        for k in range(1 << n_bits):
            bstr = format(k, f"0{n_bits}b")
            p_ideal = raw_probs.get(bstr, 0.0)
            p_noisy = noise_fid * p_ideal + (1.0 - noise_fid) * uniform_p
            if p_noisy > 1e-9:
                noisy_probs[bstr] = p_noisy
        raw_probs = noisy_probs

    eff_manifest = manifest or {
        "chip": program.chip,
        "post_select": program.post_select,
    }
    return canonicalize_histogram(
        raw_probs,
        eff_manifest,
        shots=shots,
        little_endian_input=False,
        chip=program.chip,
        mode="local-noise" if use_noise else "local",
        cost_usd=0.0,
        estimated_fidelity=fid,
    )


def _simulate_ising_annealer(
    program: MaxwellProgram,
    manifest: dict[str, Any],
    shots: int,
    chip: ChipRecord,
) -> ExecutionResult:
    """Evaluate classical Ising Hamiltonian E(z) = sum h_i z_i + sum J_ij z_i z_j to find ground state."""
    active_phys = list(program.initial_layout)
    n = len(active_phys)
    phys_to_idx = {p: i for i, p in enumerate(active_phys)}

    h: dict[int, float] = defaultdict(float)
    j_couplings: dict[tuple[int, int], float] = defaultdict(float)

    for inst in program.instructions:
        g = inst.gate.lower()
        if g == "rz" and len(inst.qubits) == 1:
            idx = phys_to_idx.get(inst.qubits[0], 0)
            h[idx] += float(inst.params[0]) if inst.params else 0.0
        elif g in ("rzz", "cz", "cx") and len(inst.qubits) == 2:
            u = phys_to_idx.get(inst.qubits[0], 0)
            v = phys_to_idx.get(inst.qubits[1], 1)
            j_couplings[(u, v)] += float(inst.params[0]) if inst.params else 1.0

    best_e = float("inf")
    ground_states: list[str] = []
    search_n = min(n, 12)
    for state_int in range(1 << search_n):
        bstr = format(state_int, f"0{search_n}b")
        spins = [1.0 if ch == "0" else -1.0 for ch in bstr]
        energy = sum(h_val * spins[i] for i, h_val in h.items() if i < search_n)
        energy += sum(
            j_val * spins[u] * spins[v]
            for (u, v), j_val in j_couplings.items()
            if u < search_n and v < search_n
        )
        if energy < best_e - 1e-9:
            best_e = energy
            ground_states = [bstr]
        elif abs(energy - best_e) <= 1e-9:
            ground_states.append(bstr)

    raw_probs = {gs: 1.0 / len(ground_states) for gs in ground_states}
    return canonicalize_histogram(
        raw_probs,
        manifest or {"chip": chip.name, "post_select": program.post_select},
        shots=shots,
        chip=chip.name,
        mode="local",
        cost_usd=0.0,
    )
