"""Maxwell — Physical Quantum Hardware ISA, Router, Synthesizer, Verifier & Emitter."""

from __future__ import annotations

from typing import Any

from bohr.ir import BohrOp, BohrProgram, gate_matrix_1q
from maxwell.emit import (
    SUPPORTED_DIALECTS,
    build_manifest,
    emit_artifact,
    validate_manifest,
)
from maxwell.ir import (
    MaxwellInst,
    MaxwellProgram,
    dump_mxw,
    dump_mxw_json,
    load_mxw,
    load_mxw_json,
    simulate_maxwell_unitary,
    to_mxw_dict,
    validate_mxw_json,
)
from maxwell.placement import (
    compute_greedy_layout,
    find_vf2_zero_swap_layout,
    select_initial_layout,
)
from maxwell.registry import (
    ChipProfile,
    ChipRecord,
    list_chip_ids,
    list_chips,
    load_chip,
    load_chip_profile,
    normalize_chip_name,
)
from maxwell.routing import (
    RoutingResult,
    apply_deferred_measurement_pass,
    route_lightsabre,
    schedule_rydberg_blockade_layers,
)
from maxwell.synthesis import (
    apply_virtual_z_pass,
    fuse_and_resynthesize_1q_runs,
    synthesize_1q_unitary,
    synthesize_2q_op,
)
from maxwell.verify import (
    MaxwellVerificationError,
    MaxwellVerifyError,
    MaxwellViolation,
    PhysicalMetrics,
    compute_physical_metrics,
    compute_process_fidelity,
    verify_maxwell,
    verify_maxwell_program,
    verify_unitary_equivalence,
)


MaxwellCompileResult = MaxwellProgram


def compile_bohr_to_maxwell(
    bohr_program: BohrProgram,
    chip_name: str = "ibm_fez",
    opt_level: int = 2,
    verify: bool = True,
    check_equivalence: bool = True,
    *,
    target_chip: str | None = None,
    dialect: str | None = None,
    shots: int = 1000,
    seed: int = 42,
) -> MaxwellProgram:
    """Compile a logical BohrProgram into a verified physical MaxwellProgram for `chip_name`."""
    resolved_chip_name = target_chip if target_chip is not None else chip_name
    chip = load_chip(resolved_chip_name)

    # 1. Principle of Deferred Measurement rewrite for W7: none / terminal_measure_only targets
    work_prog, deferred_applied = apply_deferred_measurement_pass(bohr_program, chip)

    # 2. Initial Placement (VF2PostLayout + Greedy Seed) & 16-Trial LightSABRE Routing
    routing: RoutingResult = route_lightsabre(work_prog, chip, opt_level=opt_level)

    # 3. Synthesize 1Q and 2Q gates into target native basis & entangler
    raw_insts: list[MaxwellInst] = []
    post_select: dict[str, int] = {}

    for op in routing.routed_ops:
        g = op.gate.lower()
        if g == "nop":
            continue
        if g == "barrier":
            raw_insts.append(
                MaxwellInst(gate="barrier", qubits=tuple(q.index for q in op.qubits))
            )
            continue
        if g == "measure":
            p_q = op.qubits[0].index
            b_idx = op.clbits[0] if op.clbits else 0
            meta = dict(op.metadata)
            if "post_select" in meta:
                post_select[str(b_idx)] = int(meta["post_select"])
            raw_insts.append(
                MaxwellInst(gate="measure", qubits=(p_q,), clbits=(b_idx,), metadata=meta)
            )
            continue
        if g == "reset":
            if chip.reset:
                raw_insts.append(MaxwellInst(gate="reset", qubits=(op.qubits[0].index,)))
            continue

        if chip.modality == "quantum_annealing":
            # Ising annealer native gates: rz(h_i), rzz(J_ij)
            if len(op.qubits) == 1:
                theta = float(op.params[0]) if op.params else 1.0
                raw_insts.append(
                    MaxwellInst(gate="rz", qubits=(op.qubits[0].index,), params=(theta,))
                )
            elif len(op.qubits) == 2:
                theta = float(op.params[0]) if op.params else 1.0
                raw_insts.append(
                    MaxwellInst(
                        gate="rzz",
                        qubits=(op.qubits[0].index, op.qubits[1].index),
                        params=(theta,),
                    )
                )
            continue

        if len(op.qubits) == 1:
            u2 = gate_matrix_1q(g, op.params, op.unitary_matrix)
            if u2 is not None:
                raw_insts.extend(
                    synthesize_1q_unitary(
                        u2,
                        op.qubits[0].index,
                        chip.basis,
                        condition_bit=op.condition_bit,
                        condition_val=op.condition_val,
                    )
                )
        elif len(op.qubits) == 2:
            raw_insts.extend(synthesize_2q_op(op, chip))

    # 4. Fuse contiguous 1Q gates across 2Q KAK boundaries and resynthesize into target basis
    if opt_level >= 1 and chip.modality != "quantum_annealing":
        fused_insts = fuse_and_resynthesize_1q_runs(raw_insts, chip)
    else:
        fused_insts = raw_insts

    # 5. Apply Virtual-Z frame tracking (explicit 0ns rz vs absorbed phase shift)
    vz_insts, vz_count = apply_virtual_z_pass(fused_insts, chip)

    # 6. Rydberg blockade radius R_b conflict scheduling for neutral-atom targets
    final_insts, rydberg_layers = schedule_rydberg_blockade_layers(vz_insts, chip)

    mxw_prog = MaxwellProgram(
        name=bohr_program.name,
        chip=chip.name,
        num_qubits=bohr_program.num_qubits,
        num_clbits=bohr_program.num_clbits,
        initial_layout=routing.initial_layout,
        final_layout=routing.final_layout,
        routed_swaps=routing.swap_count,
        instructions=final_insts,
        post_select=post_select,
        metadata={
            "routed_swaps": routing.swap_count,
            "fused_swaps": routing.fused_swap_count,
            "virtual_z_count": vz_count,
            "is_vf2_exact": routing.is_vf2_exact,
            "deferred_measurement_applied": deferred_applied,
            "rydberg_layers": rydberg_layers,
        },
    )

    # 7. Compute physical resource metrics
    metrics = compute_physical_metrics(
        mxw_prog,
        chip=chip,
        routed_swaps=routing.swap_count,
        fused_swaps=routing.fused_swap_count,
        virtual_z_count=vz_count,
    )
    mxw_prog.metadata["metrics"] = {
        "count_1q_pulse": metrics.count_1q_pulse,
        "count_virtual_z": metrics.count_virtual_z,
        "count_2q": metrics.count_2q,
        "two_q_breakdown": metrics.two_q_breakdown,
        "routed_swaps": metrics.routed_swaps,
        "fused_swaps": metrics.fused_swaps,
        "depth": metrics.depth,
        "two_q_depth": metrics.two_q_depth,
        "duration_ns": metrics.duration_ns,
        "estimated_fidelity": metrics.estimated_fidelity,
    }

    # 8. Static Hardware Verification (W1-W9)
    if verify:
        verify_maxwell_program(mxw_prog, chip=chip, raise_on_error=True)

    # 9. Exact Unitary Equivalence Check for N <= 10
    if (
        check_equivalence
        and bohr_program.num_qubits <= 10
        and chip.modality != "quantum_annealing"
        and chip.basis != "discrete"
    ):
        verify_unitary_equivalence(work_prog, mxw_prog)

    # 10. Emit default or requested dialect artifact & sidecar manifest
    resolved_dialect = dialect if dialect is not None else chip.submit.dialect
    raw_artifact = emit_artifact(mxw_prog, dialect=resolved_dialect, chip=chip)
    mxw_prog.artifact_text = (
        raw_artifact.decode("utf-8", errors="replace")
        if isinstance(raw_artifact, bytes)
        else raw_artifact
    )
    mxw_prog.manifest = build_manifest(
        mxw_prog,
        raw_artifact,
        dialect=resolved_dialect,
        chip=chip,
        metrics=metrics,
        routed_swaps=routing.swap_count,
        fused_swaps=routing.fused_swap_count,
        virtual_z_count=vz_count,
        shots=shots,
    )

    return mxw_prog


__all__ = [
    "ChipProfile",
    "ChipRecord",
    "MaxwellInst",
    "MaxwellProgram",
    "MaxwellVerificationError",
    "MaxwellVerifyError",
    "MaxwellViolation",
    "PhysicalMetrics",
    "RoutingResult",
    "SUPPORTED_DIALECTS",
    "apply_deferred_measurement_pass",
    "apply_virtual_z_pass",
    "build_manifest",
    "compile_bohr_to_maxwell",
    "compute_greedy_layout",
    "compute_physical_metrics",
    "compute_process_fidelity",
    "dump_mxw",
    "dump_mxw_json",
    "emit_artifact",
    "find_vf2_zero_swap_layout",
    "fuse_and_resynthesize_1q_runs",
    "list_chip_ids",
    "list_chips",
    "load_chip",
    "load_chip_profile",
    "load_mxw",
    "load_mxw_json",
    "normalize_chip_name",
    "route_lightsabre",
    "schedule_rydberg_blockade_layers",
    "select_initial_layout",
    "simulate_maxwell_unitary",
    "synthesize_1q_unitary",
    "synthesize_2q_op",
    "to_mxw_dict",
    "validate_manifest",
    "validate_mxw_json",
    "verify_maxwell",
    "verify_maxwell_program",
    "verify_unitary_equivalence",
]
