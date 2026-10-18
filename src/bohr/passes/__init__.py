"""Bohr fixed-point optimization pipeline (-O0 through -O3)."""

from __future__ import annotations

from collections.abc import Callable

from bohr.ir import BohrProgram
from bohr.passes.cancel_inverses import run_cancel_inverses
from bohr.passes.commute_push import run_commute_push
from bohr.passes.constant_prop import run_constant_prop
from bohr.passes.dead_gate_elim import run_dead_gate_elim
from bohr.passes.merge_rotations import run_merge_rotations
from bohr.passes.phase_poly import run_phase_poly
from bohr.passes.state_prep_3q import run_state_prep_3q
from bohr.passes.su2_fusion import run_su2_fusion
from bohr.passes.su4_consolidate import run_su4_consolidate

PASS_REGISTRY: dict[str, Callable[[BohrProgram], tuple[BohrProgram, bool]]] = {
    "constant_prop": run_constant_prop,
    "cancel_inverses": run_cancel_inverses,
    "merge_rotations": run_merge_rotations,
    "commute_push": run_commute_push,
    "phase_poly": run_phase_poly,
    "state_prep_3q": run_state_prep_3q,
    "su2_fusion": run_su2_fusion,
    "su4_consolidate": run_su4_consolidate,
    "dead_gate_elim": run_dead_gate_elim,
}


def optimize_bohr(
    prog: BohrProgram,
    opt_level: int = 2,
    max_rounds: int = 16,
    passes: list[str] | None = None,
) -> BohrProgram:
    """
    Run the Bohr Linear Quantum SSA optimizer up to `max_rounds` until fixed-point convergence.
    """
    current = prog.copy()
    current.verify_linearity()

    if passes is not None:
        pass_Order = []
        for p in passes:
            pname = p.strip()
            if pname not in PASS_REGISTRY:
                raise ValueError(f"Unknown Bohr optimization pass '{pname}'; valid passes: {sorted(PASS_REGISTRY)}")
            pass_Order.append(PASS_REGISTRY[pname])
    elif opt_level <= 0:
        return current
    elif opt_level == 1:
        pass_Order = [
            run_constant_prop,
            run_cancel_inverses,
            run_merge_rotations,
            run_constant_prop,
            run_dead_gate_elim,
        ]
    elif opt_level == 2:
        pass_Order = [
            run_constant_prop,
            run_cancel_inverses,
            run_merge_rotations,
            run_commute_push,
            run_cancel_inverses,
            run_merge_rotations,
            run_phase_poly,
            run_cancel_inverses,
            run_su2_fusion,
            run_constant_prop,
            run_dead_gate_elim,
        ]
    else:
        pass_Order = [
            run_state_prep_3q,
            run_constant_prop,
            run_cancel_inverses,
            run_merge_rotations,
            run_commute_push,
            run_cancel_inverses,
            run_merge_rotations,
            run_phase_poly,
            run_cancel_inverses,
            run_su4_consolidate,
            run_su2_fusion,
            run_constant_prop,
            run_dead_gate_elim,
        ]

    for _round in range(max_rounds):
        round_changed = False
        for pass_fn in pass_Order:
            current, changed = pass_fn(current)
            current.verify_linearity()
            if changed:
                round_changed = True
        if not round_changed:
            break

    return current


__all__ = [
    "PASS_REGISTRY",
    "optimize_bohr",
    "run_cancel_inverses",
    "run_commute_push",
    "run_constant_prop",
    "run_dead_gate_elim",
    "run_merge_rotations",
    "run_phase_poly",
    "run_state_prep_3q",
    "run_su2_fusion",
    "run_su4_consolidate",
]
