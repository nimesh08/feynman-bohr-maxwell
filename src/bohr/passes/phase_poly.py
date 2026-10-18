"""ZX Phase-Polynomial synthesis and parity-table phase folding pass."""

from __future__ import annotations

import math

from bohr.ir import BohrOp, BohrProgram

_EPS = 1e-11

_PHASE_GATE_INFO: dict[str, tuple[float, float]] = {
    "z": (math.pi, 0.5 * math.pi),
    "s": (0.5 * math.pi, 0.25 * math.pi),
    "sdg": (-0.5 * math.pi, -0.25 * math.pi),
    "t": (0.25 * math.pi, 0.125 * math.pi),
    "tdg": (-0.25 * math.pi, -0.125 * math.pi),
}


def _is_cnot_or_phase(op: BohrOp) -> bool:
    if op.metadata.get("condition"):
        return False
    name = op.op.lower()
    if name == "cx":
        return True
    if name in ("rz", "p", "u1") and len(op.params) == 1:
        return True
    if name in _PHASE_GATE_INFO:
        return True
    return False


def _extract_rz_equiv(op: BohrOp) -> tuple[float, float]:
    """Return (rz_theta, global_phase_offset) for a Z-phase 1Q gate."""
    name = op.op.lower()
    if name == "rz":
        return float(op.params[0]), 0.0
    if name in ("p", "u1"):
        th = float(op.params[0])
        return th, 0.5 * th
    if name in _PHASE_GATE_INFO:
        return _PHASE_GATE_INFO[name]
    raise ValueError(f"Not a phase gate: {op.op}")


def run_phase_poly(prog: BohrProgram) -> tuple[BohrProgram, bool]:
    """
    Identify contiguous {cx, rz, p, z, s, sdg, t, tdg} regions, track F_2 parity vectors
    across CNOTs, fold phases sharing identical parity expressions, and eliminate cancelled
    phase gadgets and redundant CNOT pairs.
    """
    ops = [op.copy() for op in prog.topological_ops(include_alloc=False)]
    n_qubits = prog.num_qubits
    if n_qubits == 0 or not ops:
        return prog, False

    changed = False
    global_phase = prog.global_phase
    new_ops: list[BohrOp] = []

    i = 0
    total = len(ops)
    while i < total:
        if not _is_cnot_or_phase(ops[i]):
            new_ops.append(ops[i])
            i += 1
            continue

        # Collect maximal contiguous {cx, phase} region
        j = i
        while j < total and _is_cnot_or_phase(ops[j]):
            j += 1

        region = [op.copy() for op in ops[i:j]]
        if len(region) < 2:
            new_ops.extend(region)
            i = j
            continue

        # Track parity bitmask (int) for each qubit wire within the region
        parities: dict[int, int] = {q: (1 << q) for q in range(n_qubits)}
        # Map parity_bitmask -> index in `region` of the first phase gate with that parity
        first_phase_for_parity: dict[int, int] = {}
        accumulated_theta: dict[int, float] = {}
        removed_in_region: set[int] = set()
        region_changed = False

        for r_idx, rop in enumerate(region):
            if rop.op.lower() == "cx":
                c, t = rop.qubits[0], rop.qubits[1]
                parities[t] ^= parities[c]
            else:
                q = rop.qubits[0]
                p_mask = parities[q]
                theta, gp = _extract_rz_equiv(rop)
                if p_mask in first_phase_for_parity:
                    first_idx = first_phase_for_parity[p_mask]
                    accumulated_theta[first_idx] += theta
                    global_phase += gp
                    removed_in_region.add(r_idx)
                    region_changed = True
                else:
                    first_phase_for_parity[p_mask] = r_idx
                    accumulated_theta[r_idx] = theta
                    # Only convert to rz if another gate folds into it later; store gp for potential fold
                    rop.metadata["_phase_poly_gp"] = gp

        if region_changed:
            changed = True
            rebuilt_region: list[BohrOp] = []
            for r_idx, rop in enumerate(region):
                if r_idx in removed_in_region:
                    continue
                gp_init = rop.metadata.pop("_phase_poly_gp", 0.0)
                if r_idx in accumulated_theta and any(
                    k in removed_in_region for k in range(r_idx + 1, len(region))
                ):
                    total_th = accumulated_theta[r_idx]
                    # Check if another gate actually merged into r_idx
                    orig_th, _ = _extract_rz_equiv(rop)
                    if abs(total_th - orig_th) > _EPS:
                        global_phase += gp_init
                        if abs(total_th) < _EPS:
                            continue
                        rebuilt_region.append(
                            BohrOp(
                                op="rz",
                                qubits=list(rop.qubits),
                                params=[total_th],
                                metadata=dict(rop.metadata),
                            )
                        )
                        continue
                rebuilt_region.append(rop)
            new_ops.extend(rebuilt_region)
        else:
            for rop in region:
                rop.metadata.pop("_phase_poly_gp", None)
            new_ops.extend(region)

        i = j

    if not changed:
        return prog, False

    return (
        BohrProgram.from_ops(
            ops=new_ops,
            module_name=prog.module_name,
            num_qubits=prog.num_qubits,
            num_clbits=prog.num_clbits,
            global_phase=global_phase,
            metadata=prog.metadata,
        ),
        True,
    )
