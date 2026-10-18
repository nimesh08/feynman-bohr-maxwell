"""2-Qubit Cartan SU(4) KAK Synthesis across all 10 hardware entanglers."""

from __future__ import annotations

import math

import numpy as np

from bohr.ir import BohrOp, gate_matrix_1q, gate_matrix_2q
from bohr.passes.su4_consolidate import (
    cartan_kak_decompose,
    synthesize_cartan_to_cx_ops,
)
from maxwell.ir import MaxwellInst
from maxwell.registry.loader import ChipRecord
from maxwell.synthesis.euler_1q import synthesize_1q_unitary

_EPS = 1e-7

_SWAP_MAT = np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
    dtype=np.complex128,
)
_H_MAT = np.array([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2.0)
_S_MAT = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
_SDG_MAT = np.array([[1, 0], [0, -1j]], dtype=np.complex128)
_Z_MAT = np.array([[1, 0], [0, -1]], dtype=np.complex128)
_X_MAT = np.array([[0, 1], [1, 0]], dtype=np.complex128)


def _rz_mat(theta: float) -> np.ndarray:
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    return np.array([[c - 1j * s, 0.0], [0.0, c + 1j * s]], dtype=np.complex128)


def _rx_mat(theta: float) -> np.ndarray:
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)


def synthesize_cx_to_entangler(
    q0: int,
    q1: int,
    chip: ChipRecord,
) -> list[MaxwellInst]:
    """Lower a single canonical `CX(q0, q1)` into `chip.entangler` and `chip.basis`.

    Handles all 10 hardware entanglers (`cx`, `cz`, `iswap`, `sqrt_iswap`, `syc`,
    `ecr`, `zz`, `rxx`, `ms`, `sqrt_swap`) and `directed_2q` edge reversal.
    """
    basis = chip.basis
    ent = chip.entangler

    # Handle directed 2Q edge constraint (e.g. OQC Toshiko / Lucy `ecr`)
    if chip.directed_2q and not chip.is_edge_legal(q0, q1) and chip.is_reverse_edge_legal(q0, q1):
        # Reverse CX direction via H on both wires: CX(q0, q1) = (H ⊗ H) CX(q1, q0) (H ⊗ H)
        out: list[MaxwellInst] = []
        out.extend(synthesize_1q_unitary(_H_MAT, q0, basis))
        out.extend(synthesize_1q_unitary(_H_MAT, q1, basis))
        out.extend(_synthesize_legal_cx(q1, q0, ent, basis, chip))
        out.extend(synthesize_1q_unitary(_H_MAT, q0, basis))
        out.extend(synthesize_1q_unitary(_H_MAT, q1, basis))
        return out

    return _synthesize_legal_cx(q0, q1, ent, basis, chip)


def _synthesize_legal_cx(
    q0: int,
    q1: int,
    ent: str,
    basis: str,
    chip: ChipRecord,
) -> list[MaxwellInst]:
    """Synthesize CX(q0, q1) assuming (q0, q1) is a legal hardware arc."""
    out: list[MaxwellInst] = []

    if ent == "cx" or ent == "":
        out.append(MaxwellInst(gate="cx", qubits=(q0, q1)))
        return out

    if ent == "cz":
        # CX(q0, q1) = (I ⊗ H) * CZ(q0, q1) * (I ⊗ H)
        out.extend(synthesize_1q_unitary(_H_MAT, q1, basis))
        out.append(MaxwellInst(gate="cz", qubits=(q0, q1)))
        out.extend(synthesize_1q_unitary(_H_MAT, q1, basis))
        return out

    if ent == "ecr":
        # CX(q0, q1) = (Rz(-pi/2)*X ⊗ Rx(-pi/2)) * ECR(q0, q1)
        out.append(MaxwellInst(gate="ecr", qubits=(q0, q1)))
        out.extend(synthesize_1q_unitary(_rz_mat(-math.pi / 2.0) @ _X_MAT, q0, basis))
        out.extend(synthesize_1q_unitary(_rx_mat(-math.pi / 2.0), q1, basis))
        return out

    if ent in ("zz", "rzz"):
        # CX(q0, q1) = (Rz(-pi/2) ⊗ H*Rz(-pi/2)) * ZZ(q0, q1) * (I ⊗ H)
        out.extend(synthesize_1q_unitary(_H_MAT, q1, basis))
        gate_name = "rzz" if ent == "rzz" else "zz"
        params = (math.pi / 2.0,) if (ent == "rzz" or chip.vendor == "ionq") else ()
        out.append(MaxwellInst(gate=gate_name, qubits=(q0, q1), params=params))
        out.extend(synthesize_1q_unitary(_rz_mat(-math.pi / 2.0), q0, basis))
        out.extend(synthesize_1q_unitary(_H_MAT @ _rz_mat(-math.pi / 2.0), q1, basis))
        return out

    if ent in ("rxx", "ms"):
        # CX(q0, q1) = (Rz(-pi/2)*H ⊗ Rx(-pi/2)) * RXX(pi/2) * (H ⊗ I)
        out.extend(synthesize_1q_unitary(_H_MAT, q0, basis))
        if ent == "rxx":
            out.append(MaxwellInst(gate="rxx", qubits=(q0, q1), params=(math.pi / 2.0,)))
        else:
            out.append(MaxwellInst(gate="ms", qubits=(q0, q1), params=(math.pi / 2.0, 0.0, 0.0)))
        out.extend(synthesize_1q_unitary(_rz_mat(-math.pi / 2.0) @ _H_MAT, q0, basis))
        out.extend(synthesize_1q_unitary(_rx_mat(-math.pi / 2.0), q1, basis))
        return out

    if ent == "iswap":
        if "cz" in chip.native_gates or "cz" in chip.secondary_entanglers:
            out.extend(synthesize_1q_unitary(_H_MAT, q1, basis))
            out.append(MaxwellInst(gate="cz", qubits=(q0, q1)))
            out.extend(synthesize_1q_unitary(_H_MAT, q1, basis))
            return out
        # Pure 2-iSWAP exact decomposition of CX(q0, q1):
        # CX(q0, q1) = (S*Z ⊗ Sdg*H) * iSWAP * (Rx(pi/2) ⊗ I) * iSWAP * (I ⊗ S)
        out.extend(synthesize_1q_unitary(_S_MAT, q1, basis))
        out.append(MaxwellInst(gate="iswap", qubits=(q0, q1)))
        out.extend(synthesize_1q_unitary(_rx_mat(math.pi / 2.0), q0, basis))
        out.append(MaxwellInst(gate="iswap", qubits=(q0, q1)))
        out.extend(synthesize_1q_unitary(_S_MAT @ _Z_MAT, q0, basis))
        out.extend(synthesize_1q_unitary(_SDG_MAT @ _H_MAT, q1, basis))
        return out

    if ent == "sqrt_iswap":
        # iSWAP = sqrt_iswap * sqrt_iswap
        out.extend(synthesize_1q_unitary(_S_MAT, q1, basis))
        out.append(MaxwellInst(gate="sqrt_iswap", qubits=(q0, q1)))
        out.append(MaxwellInst(gate="sqrt_iswap", qubits=(q0, q1)))
        out.extend(synthesize_1q_unitary(_rx_mat(math.pi / 2.0), q0, basis))
        out.append(MaxwellInst(gate="sqrt_iswap", qubits=(q0, q1)))
        out.append(MaxwellInst(gate="sqrt_iswap", qubits=(q0, q1)))
        out.extend(synthesize_1q_unitary(_S_MAT @ _Z_MAT, q0, basis))
        out.extend(synthesize_1q_unitary(_SDG_MAT @ _H_MAT, q1, basis))
        return out

    if ent == "syc":
        # (SYC * (Z ⊗ I) * SYC * (Z ⊗ I))^3 = CZ
        out.extend(synthesize_1q_unitary(_H_MAT, q1, basis))
        for _ in range(3):
            out.extend(synthesize_1q_unitary(_Z_MAT, q0, basis))
            out.append(MaxwellInst(gate="syc", qubits=(q0, q1)))
            out.extend(synthesize_1q_unitary(_Z_MAT, q0, basis))
            out.append(MaxwellInst(gate="syc", qubits=(q0, q1)))
        out.extend(synthesize_1q_unitary(_H_MAT, q1, basis))
        return out

    if ent == "sqrt_swap":
        # Loss-DiVincenzo exact 2-sqrt_swap CZ:
        # CZ(q0, q1) = (S ⊗ Sdg) * sqrt_swap * (Z ⊗ I) * sqrt_swap
        out.extend(synthesize_1q_unitary(_H_MAT, q1, basis))
        out.append(MaxwellInst(gate="sqrt_swap", qubits=(q0, q1)))
        out.extend(synthesize_1q_unitary(_Z_MAT, q0, basis))
        out.append(MaxwellInst(gate="sqrt_swap", qubits=(q0, q1)))
        out.extend(synthesize_1q_unitary(_S_MAT, q0, basis))
        out.extend(synthesize_1q_unitary(_SDG_MAT, q1, basis))
        out.extend(synthesize_1q_unitary(_H_MAT, q1, basis))
        return out

    raise ValueError(f"Unsupported 2Q entangler '{ent}'")


def synthesize_su4_for_entangler(
    u4: np.ndarray,
    q0: int,
    q1: int,
    entangler: str = "cz",
    basis: str = "zsx",
    allow_rzz: bool = False,
) -> list[MaxwellInst]:
    """Synthesize an arbitrary 4x4 SU(4) unitary `u4` on `(q0, q1)` into `entangler` and `basis`."""
    from dataclasses import replace

    from maxwell.registry.loader import load_chip

    base_chip = replace(
        load_chip("ibm_fez"),
        entangler=entangler,
        basis=basis,
        secondary_entanglers=("rzz",) if allow_rzz else (),
        native_gates=("rz", "sx", "x", entangler) + (("rzz",) if allow_rzz else ()),
    )
    kak_ops, _gp = synthesize_cartan_to_cx_ops(u4, q0, q1)
    result: list[MaxwellInst] = []
    for kop in kak_ops:
        q_indices = [int(getattr(q, "index", q)) for q in kop.qubits]
        gname = getattr(kop, "op", getattr(kop, "gate", "")).lower()
        meta = (
            kop.unitary_matrix
            if getattr(kop, "unitary_matrix", None) is not None
            else getattr(kop, "metadata", None)
        )
        if len(q_indices) == 1:
            m1 = gate_matrix_1q(gname, kop.params, meta)
            if m1 is not None:
                result.extend(synthesize_1q_unitary(m1, q_indices[0], basis))
        elif len(q_indices) == 2 and gname == "cx":
            result.extend(
                _synthesize_legal_cx(q_indices[0], q_indices[1], entangler, basis, base_chip)
            )
    return result


def synthesize_2q_op(
    op: BohrOp,
    chip: ChipRecord,
) -> list[MaxwellInst]:
    """Synthesize any 2Q BohrOp onto `chip` using Cartan KAK & target entangler."""
    q0 = int(getattr(op.qubits[0], "index", op.qubits[0]))
    q1 = int(getattr(op.qubits[1], "index", op.qubits[1]))
    basis = chip.basis
    ent = chip.entangler
    g = getattr(op, "op", getattr(op, "gate", "")).lower()
    meta = (
        op.unitary_matrix
        if getattr(op, "unitary_matrix", None) is not None
        else getattr(op, "metadata", None)
    )

    # Fast path 1: Direct fractional RZZ(theta) on targets supporting rzz or parameterized zz
    if g in ("rzz", "zz") and (
        "rzz" in chip.native_gates
        or "rzz" in chip.secondary_entanglers
        or (ent == "zz" and chip.vendor == "ionq")
    ):
        theta = float(op.params[0]) if op.params else math.pi / 2.0
        if "rzz" in chip.native_gates or "rzz" in chip.secondary_entanglers:
            return [MaxwellInst(gate="rzz", qubits=(q0, q1), params=(theta,))]
        return [MaxwellInst(gate="zz", qubits=(q0, q1), params=(theta,))]

    # Fast path 2: Direct CX / CZ when no KAK resynthesis needed
    if g == "cx":
        return synthesize_cx_to_entangler(q0, q1, chip)
    if g == "cz" and ("cz" in chip.native_gates or ent == "cz"):
        if chip.directed_2q and not chip.is_edge_legal(q0, q1) and chip.is_reverse_edge_legal(q0, q1):
            return [MaxwellInst(gate="cz", qubits=(q1, q0))]
        return [MaxwellInst(gate="cz", qubits=(q0, q1))]

    # Extract 4x4 unitary matrix for general 2Q gate / su4 / swap
    u4 = gate_matrix_2q(g, op.params, meta)
    if u4 is None:
        return synthesize_cx_to_entangler(q0, q1, chip)

    # If directed_2q and (q0, q1) is reversed, conjugate by SWAP to synthesize on legal arc (q1, q0)
    if chip.directed_2q and not chip.is_edge_legal(q0, q1) and chip.is_reverse_edge_legal(q0, q1):
        u4 = _SWAP_MAT @ u4 @ _SWAP_MAT
        q0, q1 = q1, q0

    _gp, a0, a1, (x, y, z), b0, b1 = cartan_kak_decompose(u4)
    i_mat = np.eye(2, dtype=np.complex128)
    h_mat = gate_matrix_1q("h")
    rx_p = gate_matrix_1q("rx", [0.5 * math.pi])
    rx_m = gate_matrix_1q("rx", [-0.5 * math.pi])
    rz_p = gate_matrix_1q("rz", [0.5 * math.pi])
    rz_m = gate_matrix_1q("rz", [-0.5 * math.pi])
    x_mat = gate_matrix_1q("x")
    z_mat = gate_matrix_1q("z")

    # Single-axis phase gadget exp(i * c * P kron P): synthesize with 1 native fractional entangler
    single_axis: tuple[str, float] | None = None
    if abs(y) < 1e-6 and abs(z) < 1e-6 and abs(x) > 1e-6:
        single_axis = ("X", x)
    elif abs(x) < 1e-6 and abs(z) < 1e-6 and abs(y) > 1e-6:
        single_axis = ("Y", y)
    elif abs(x) < 1e-6 and abs(y) < 1e-6 and abs(z) > 1e-6:
        single_axis = ("Z", z)

    if single_axis is not None:
        axis_name, c_val = single_axis
        has_rzz = "rzz" in chip.native_gates or "rzz" in chip.secondary_entanglers
        has_zz = "zz" in chip.native_gates or (ent == "zz" and chip.vendor == "ionq")
        has_rxx = "rxx" in chip.native_gates or ent == "rxx"
        has_ms = "ms" in chip.native_gates or ent == "ms"
        is_clifford_cx = abs(abs(c_val) - 0.25 * math.pi) < 1e-5

        if (has_rzz or has_zz) and (
            ent in ("rzz", "zz") or not is_clifford_cx
        ):
            if axis_name == "Z":
                q_rot, q_rot_dag = i_mat, i_mat
            elif axis_name == "X":
                q_rot, q_rot_dag = h_mat, h_mat
            else:
                q_rot, q_rot_dag = rx_m, rx_p
            g_ent = "zz" if (ent == "zz" and has_zz) or not has_rzz else "rzz"
            out_z: list[MaxwellInst] = []
            out_z.extend(synthesize_1q_unitary(q_rot_dag @ b0, q0, basis))
            out_z.extend(synthesize_1q_unitary(q_rot_dag @ b1, q1, basis))
            out_z.append(MaxwellInst(gate=g_ent, qubits=(q0, q1), params=(-2.0 * c_val,)))
            out_z.extend(synthesize_1q_unitary(a0 @ q_rot, q0, basis))
            out_z.extend(synthesize_1q_unitary(a1 @ q_rot, q1, basis))
            return out_z

        if (has_rxx or has_ms) and (
            ent in ("rxx", "ms") or not is_clifford_cx
        ):
            if axis_name == "X":
                q_rot, q_rot_dag = i_mat, i_mat
            elif axis_name == "Z":
                q_rot, q_rot_dag = h_mat, h_mat
            else:
                q_rot, q_rot_dag = rz_p, rz_m
            out_x: list[MaxwellInst] = []
            out_x.extend(synthesize_1q_unitary(q_rot_dag @ b0, q0, basis))
            out_x.extend(synthesize_1q_unitary(q_rot_dag @ b1, q1, basis))
            if has_rxx and ent == "rxx":
                out_x.append(MaxwellInst(gate="rxx", qubits=(q0, q1), params=(-2.0 * c_val,)))
            else:
                out_x.append(
                    MaxwellInst(gate="ms", qubits=(q0, q1), params=(-2.0 * c_val, 0.0, 0.0))
                )
            out_x.extend(synthesize_1q_unitary(a0 @ q_rot, q0, basis))
            out_x.extend(synthesize_1q_unitary(a1 @ q_rot, q1, basis))
            return out_x

    # Check if u4 has two +-pi/4 Cartan coordinates and one 0 coordinate when `iswap` is native (e.g. Rigetti SWAP·CX)
    if "iswap" in chip.native_gates or ent == "iswap":
        iswap_axes: tuple[float, float, np.ndarray, np.ndarray] | None = None
        if (
            abs(z) < 1e-6
            and abs(abs(x) - 0.25 * math.pi) < 1e-5
            and abs(abs(y) - 0.25 * math.pi) < 1e-5
        ):
            iswap_axes = (x, y, i_mat, i_mat)
        elif (
            abs(y) < 1e-6
            and abs(abs(x) - 0.25 * math.pi) < 1e-5
            and abs(abs(z) - 0.25 * math.pi) < 1e-5
        ):
            iswap_axes = (x, z, rx_m, rx_p)
        elif (
            abs(x) < 1e-6
            and abs(abs(y) - 0.25 * math.pi) < 1e-5
            and abs(abs(z) - 0.25 * math.pi) < 1e-5
        ):
            iswap_axes = (y, z, rx_m @ rz_m, rz_p @ rx_p)

        if iswap_axes is not None:
            c1, c2, r_pre, r_post = iswap_axes
            s1 = 1 if c1 > 0 else -1
            s2 = 1 if c2 > 0 else -1
            if s1 == 1 and s2 == 1:
                l0, l1, r0, r1 = i_mat, i_mat, i_mat, i_mat
            elif s1 == -1 and s2 == -1:
                l0, l1, r0, r1 = z_mat, i_mat, z_mat, i_mat
            elif s1 == 1 and s2 == -1:
                l0, l1, r0, r1 = i_mat, x_mat, i_mat, x_mat
            else:
                l0, l1, r0, r1 = z_mat, x_mat, z_mat, x_mat
            out: list[MaxwellInst] = []
            out.extend(synthesize_1q_unitary(r0 @ r_pre @ b0, q0, basis))
            out.extend(synthesize_1q_unitary(r1 @ r_pre @ b1, q1, basis))
            out.append(MaxwellInst(gate="iswap", qubits=(q0, q1)))
            out.extend(synthesize_1q_unitary(a0 @ r_post @ l0, q0, basis))
            out.extend(synthesize_1q_unitary(a1 @ r_post @ l1, q1, basis))
            return out

    # General Cartan KAK -> <= 3 CX + 1Q unitaries -> target basis & entangler
    kak_ops, _gp = synthesize_cartan_to_cx_ops(u4, q0, q1)
    result: list[MaxwellInst] = []
    for kop in kak_ops:
        q_indices = [int(getattr(q, "index", q)) for q in kop.qubits]
        kg = getattr(kop, "op", getattr(kop, "gate", "")).lower()
        kmeta = (
            kop.unitary_matrix
            if getattr(kop, "unitary_matrix", None) is not None
            else getattr(kop, "metadata", None)
        )
        if len(q_indices) == 1:
            m1 = gate_matrix_1q(kg, kop.params, kmeta)
            if m1 is not None:
                result.extend(synthesize_1q_unitary(m1, q_indices[0], basis))
        elif len(q_indices) == 2 and kg == "cx":
            result.extend(
                synthesize_cx_to_entangler(q_indices[0], q_indices[1], chip)
            )
    return result

