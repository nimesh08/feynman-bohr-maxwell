"""Pre-routing 2-qubit SU(4) Cartan KAK consolidation pass."""

from __future__ import annotations

import cmath
import math

import numpy as np

from bohr.ir import NON_UNITARY_OPS, BohrOp, BohrProgram, gate_matrix_1q, gate_matrix_2q
from bohr.passes.su2_fusion import synthesize_1q_op_from_matrix

_EPS = 1e-10

# Magic basis matrix M (det(M) = 1, M^dagger @ M = I_4)
_MAGIC = (1.0 / math.sqrt(2.0)) * np.array(
    [
        [1.0, 0.0, 0.0, 1.0j],
        [0.0, 1.0j, 1.0, 0.0],
        [0.0, 1.0j, -1.0, 0.0],
        [1.0, 0.0, 0.0, -1.0j],
    ],
    dtype=np.complex128,
)
_MAGIC_DAG = _MAGIC.conj().T


def factor_kronecker_su2(k_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """
    If `k_mat` (4x4 unitary) is a tensor product `A kron B`, return `(A, B)` with
    `np.kron(A, B) == k_mat` to within `_EPS`; otherwise return `None`.
    """
    reshaped = k_mat.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
    u_svd, s_vals, vh_svd = np.linalg.svd(reshaped)
    if s_vals[1] > 1e-8:
        return None
    scale = math.sqrt(float(s_vals[0]))
    a = (scale * u_svd[:, 0]).reshape(2, 2)
    b = (scale * vh_svd[0, :]).reshape(2, 2)
    # Normalize A and B to be unitary (det magnitude 1)
    norm_a = math.sqrt(abs(complex(np.linalg.det(a))))
    if norm_a > 1e-12:
        a = a / norm_a
        b = b * norm_a
    if np.linalg.norm(np.kron(a, b) - k_mat) > 1e-7:
        return None
    return a, b


def cartan_kak_decompose(
    u: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, tuple[float, float, float], np.ndarray, np.ndarray]:
    """
    Exact analytical Magic-Basis Cartan KAK decomposition of any `u` in U(4):
        u == exp(i * global_phase) * (a0 kron a1) @ exp(i * (x XX + y YY + z ZZ)) @ (b0 kron b1)
    Returns `(global_phase, a0, a1, (x, y, z), b0, b1)`.
    """
    det_u = complex(np.linalg.det(u))
    gp = 0.25 * cmath.phase(det_u)
    u_su4 = u * cmath.exp(-1.0j * gp)
    if np.linalg.det(u_su4).real < 0:
        gp += 0.25 * math.pi
        u_su4 = u * cmath.exp(-1.0j * gp)
        if np.linalg.det(u_su4).real < 0:
            gp += 0.5 * math.pi
            u_su4 = u * cmath.exp(-1.0j * gp)

    # Transform to Magic Basis: U_B = M^dagger @ U_su4 @ M
    u_b = _MAGIC_DAG @ u_su4 @ _MAGIC
    p = u_b @ u_b.T
    x_sym = 0.5 * (p.real + p.real.T)
    y_sym = 0.5 * (p.imag + p.imag.T)

    # Simultaneously diagonalize commuting real symmetric matrices x_sym and y_sym
    evals_x, o_l = np.linalg.eigh(x_sym)
    # Resolve degenerate eigenspaces of x_sym using y_sym
    used = [False] * 4
    for i in range(4):
        if used[i]:
            continue
        cluster = [i]
        used[i] = True
        for j in range(i + 1, 4):
            if not used[j] and abs(evals_x[j] - evals_x[i]) < 1e-7:
                cluster.append(j)
                used[j] = True
        if len(cluster) > 1:
            v_sub = o_l[:, cluster]
            y_sub = v_sub.T @ y_sym @ v_sub
            y_sub = 0.5 * (y_sub + y_sub.T)
            _, q_sub = np.linalg.eigh(y_sub)
            o_l[:, cluster] = v_sub @ q_sub

    if np.linalg.det(o_l) < 0:
        o_l[:, 0] = -o_l[:, 0]

    d2_diag = np.diag(o_l.T @ p @ o_l)
    phases = [0.5 * cmath.phase(complex(val)) for val in d2_diag]
    # Adjust sum of phases to be 0 mod 2*pi so det(D) = 1
    phase_sum = sum(phases)
    k_round = round(phase_sum / (2.0 * math.pi))
    phases[3] -= phase_sum - k_round * 2.0 * math.pi
    if abs(cmath.exp(2.0j * phases[3]) - d2_diag[3]) > 1e-5:
        phases[3] += math.pi

    d_vec = np.array([cmath.exp(1.0j * ph) for ph in phases], dtype=np.complex128)
    w = (np.conj(d_vec)[:, None] * (o_l.T @ u_b)).real
    if np.linalg.det(w) < 0:
        phases[3] += math.pi
        d_vec[3] = -d_vec[3]
        w[3, :] = -w[3, :]

    o_r_t = w
    k_l = _MAGIC @ o_l @ _MAGIC_DAG
    k_r = _MAGIC @ o_r_t @ _MAGIC_DAG

    ab_l = factor_kronecker_su2(k_l)
    ab_r = factor_kronecker_su2(k_r)
    if ab_l is None or ab_r is None:
        raise RuntimeError("Failed to factor local SU(2)xSU(2) matrices in Cartan KAK")
    a0, a1 = ab_l
    b0, b1 = ab_r

    p0, p1, p2, p3 = phases
    cx = 0.25 * (p0 + p1 - p2 - p3)
    cy = 0.25 * (-p0 + p1 - p2 + p3)
    cz = 0.25 * (p0 - p1 - p2 + p3)

    # Fold multiples of pi/2 in (cx, cy, cz) into (a0 kron a1) so coordinates lie in [-pi/4, pi/4]
    kx = round(cx / (0.5 * math.pi))
    if kx != 0:
        cx -= kx * 0.5 * math.pi
        if kx % 2 != 0:
            x_pauli = gate_matrix_1q("x")
            a0 = a0 @ x_pauli
            a1 = a1 @ x_pauli
    ky = round(cy / (0.5 * math.pi))
    if ky != 0:
        cy -= ky * 0.5 * math.pi
        if ky % 2 != 0:
            y_pauli = gate_matrix_1q("y")
            a0 = a0 @ y_pauli
            a1 = a1 @ y_pauli
    kz = round(cz / (0.5 * math.pi))
    if kz != 0:
        cz -= kz * 0.5 * math.pi
        if kz % 2 != 0:
            z_pauli = gate_matrix_1q("z")
            a0 = a0 @ z_pauli
            a1 = a1 @ z_pauli

    # Verify global phase alignment against original u
    # exp(i (cx XX + cy YY + cz ZZ))
    d_canon = np.array(
        [
            cmath.exp(1.0j * (cx - cy + cz)),
            cmath.exp(1.0j * (cx + cy - cz)),
            cmath.exp(1.0j * (-cx - cy - cz)),
            cmath.exp(1.0j * (-cx + cy + cz)),
        ],
        dtype=np.complex128,
    )
    a_cartan = _MAGIC @ np.diag(d_canon) @ _MAGIC_DAG
    reconstructed = np.kron(a0, a1) @ a_cartan @ np.kron(b0, b1)
    overlap = np.trace(reconstructed.conj().T @ u) / 4.0
    gp_exact = cmath.phase(overlap)
    return gp_exact, a0, a1, (cx, cy, cz), b0, b1


def synthesize_cartan_to_cx_ops(
    u: np.ndarray, q0: int, q1: int
) -> tuple[list[BohrOp], float]:
    """
    Synthesize a 4x4 unitary `u` on `(q0, q1)` into `(ops, global_phase_delta)` using:
    - 0 CXs if `u` is a product state `A kron B`
    - 1 CX if `u` is locally equivalent to a single CX (Cartan coordinate (+-pi/4, 0, 0) up to permutation)
    - <= 2 CXs if at least one Cartan coordinate (x, y, or z) vanishes
    - <= 3 CXs via exact Cartan KAK decomposition otherwise.
    """
    prod = factor_kronecker_su2(u)
    if prod is not None:
        a0, a1 = prod
        ops_0: list[BohrOp] = []
        gp_0 = 0.0
        op0, gp0 = synthesize_1q_op_from_matrix(a0, q0)
        gp_0 += gp0
        if op0 is not None:
            ops_0.append(op0)
        op1, gp1 = synthesize_1q_op_from_matrix(a1, q1)
        gp_0 += gp1
        if op1 is not None:
            ops_0.append(op1)
        return ops_0, gp_0

    gp, a0, a1, (x, y, z), b0, b1 = cartan_kak_decompose(u)
    h_mat = gate_matrix_1q("h")
    rz_p = gate_matrix_1q("rz", [0.5 * math.pi])
    rz_m = gate_matrix_1q("rz", [-0.5 * math.pi])
    rx_p = gate_matrix_1q("rx", [0.5 * math.pi])
    rx_m = gate_matrix_1q("rx", [-0.5 * math.pi])
    i_mat = np.eye(2, dtype=np.complex128)

    # Check if 1-CX suffices (two of x, y, z are ~0 and the third has |c| ~ pi/4)
    one_cx_axis: tuple[float, np.ndarray, np.ndarray] | None = None
    if abs(y) < 1e-6 and abs(z) < 1e-6 and abs(abs(x) - 0.25 * math.pi) < 1e-5:
        one_cx_axis = (x, h_mat, h_mat)
    elif abs(x) < 1e-6 and abs(z) < 1e-6 and abs(abs(y) - 0.25 * math.pi) < 1e-5:
        one_cx_axis = (y, rx_m, rx_p)
    elif abs(x) < 1e-6 and abs(y) < 1e-6 and abs(abs(z) - 0.25 * math.pi) < 1e-5:
        one_cx_axis = (z, i_mat, i_mat)

    if one_cx_axis is not None:
        c_val, q_rot, q_rot_dag = one_cx_axis
        s_sign = 1.0 if c_val > 0 else -1.0
        rz_s = rz_m if s_sign > 0 else rz_p
        b0_1 = q_rot_dag @ b0
        b1_1 = h_mat @ rz_s @ q_rot_dag @ b1
        a0_1 = a0 @ q_rot @ rz_s
        a1_1 = a1 @ q_rot @ h_mat
        ops_1: list[BohrOp] = []
        gp_1 = gp - s_sign * 0.25 * math.pi
        for q, mat in ((q0, b0_1), (q1, b1_1)):
            op_1q, dgp = synthesize_1q_op_from_matrix(mat, q)
            gp_1 += dgp
            if op_1q is not None:
                ops_1.append(op_1q)
        ops_1.append(BohrOp(op="cx", qubits=[q0, q1]))
        for q, mat in ((q0, a0_1), (q1, a1_1)):
            op_1q, dgp = synthesize_1q_op_from_matrix(mat, q)
            gp_1 += dgp
            if op_1q is not None:
                ops_1.append(op_1q)
        u_1 = cmath.exp(1.0j * gp_1) * _eval_2q_block_unitary(ops_1, q0, q1)
        infid_1 = 1.0 - (abs(np.trace(u_1.conj().T @ u)) / 4.0) ** 2
        if infid_1 < 1e-7:
            return ops_1, gp_1

    # Check if 2-CX suffices (when one of x, y, z is 0)
    two_cx_params: tuple[np.ndarray, np.ndarray, float, float, np.ndarray, np.ndarray] | None = None
    if abs(y) < 1e-6:
        two_cx_params = (a0, a1, x, z, b0, b1)
    elif abs(z) < 1e-6:
        # Rx(-pi/2) Z Rx(pi/2) = Y and Rx(-pi/2) X Rx(pi/2) = X
        two_cx_params = (a0 @ rx_m, a1 @ rx_m, x, y, rx_p @ b0, rx_p @ b1)
    elif abs(x) < 1e-6:
        # Rz(pi/2) X Rz(-pi/2) = Y and Rz(pi/2) Z Rz(-pi/2) = Z
        two_cx_params = (a0 @ rz_p, a1 @ rz_p, y, z, rz_m @ b0, rz_m @ b1)

    if two_cx_params is not None:
        a0_2, a1_2, c_xx, c_zz, b0_2, b1_2 = two_cx_params
        # 2-CX exact: exp(i(c_xx XX + c_zz ZZ)) = CX(0,1) @ (Rx(-2*c_xx) kron Rz(-2*c_zz)) @ CX(0,1)
        ops_2: list[BohrOp] = []
        gp_tot = gp
        for q, mat in ((q0, b0_2), (q1, b1_2)):
            op_1q, dgp = synthesize_1q_op_from_matrix(mat, q)
            gp_tot += dgp
            if op_1q is not None:
                ops_2.append(op_1q)
        ops_2.append(BohrOp(op="cx", qubits=[q0, q1]))
        if abs(c_xx) > 1e-9:
            ops_2.append(BohrOp(op="rx", qubits=[q0], params=[-2.0 * c_xx]))
        if abs(c_zz) > 1e-9:
            ops_2.append(BohrOp(op="rz", qubits=[q1], params=[-2.0 * c_zz]))
        ops_2.append(BohrOp(op="cx", qubits=[q0, q1]))
        for q, mat in ((q0, a0_2), (q1, a1_2)):
            op_1q, dgp = synthesize_1q_op_from_matrix(mat, q)
            gp_tot += dgp
            if op_1q is not None:
                ops_2.append(op_1q)
        return ops_2, gp_tot

    # General 3-CX Vatan-Williams core using CX(0,1):
    # N(x,y,z) = exp(i*pi/4) * (Rz(pi/2) @ H kron H) @ CX(0,1)
    #            @ (H @ Rz(pi/2 - 2z) kron H @ Ry(pi/2 - 2y)) @ CX(0,1)
    #            @ (H kron Ry(2x - pi/2) @ H) @ CX(0,1) @ (H kron H @ Rz(-pi/2))
    b0_eff = h_mat @ b0
    b1_eff = h_mat @ rz_m @ b1
    a0_eff = a0 @ rz_p @ h_mat
    a1_eff = a1 @ h_mat

    mid1_q0 = h_mat
    mid1_q1 = gate_matrix_1q("ry", [2.0 * x - 0.5 * math.pi]) @ h_mat
    mid2_q0 = h_mat @ gate_matrix_1q("rz", [0.5 * math.pi - 2.0 * z])
    mid2_q1 = h_mat @ gate_matrix_1q("ry", [0.5 * math.pi - 2.0 * y])

    ops_3: list[BohrOp] = []
    gp_tot = gp + 0.25 * math.pi
    for q, mat in ((q0, b0_eff), (q1, b1_eff)):
        op_1q, dgp = synthesize_1q_op_from_matrix(mat, q)
        gp_tot += dgp
        if op_1q is not None:
            ops_3.append(op_1q)
    ops_3.append(BohrOp(op="cx", qubits=[q0, q1]))
    for q, mat in ((q0, mid1_q0), (q1, mid1_q1)):
        op_1q, dgp = synthesize_1q_op_from_matrix(mat, q)
        gp_tot += dgp
        if op_1q is not None:
            ops_3.append(op_1q)
    ops_3.append(BohrOp(op="cx", qubits=[q0, q1]))
    for q, mat in ((q0, mid2_q0), (q1, mid2_q1)):
        op_1q, dgp = synthesize_1q_op_from_matrix(mat, q)
        gp_tot += dgp
        if op_1q is not None:
            ops_3.append(op_1q)
    ops_3.append(BohrOp(op="cx", qubits=[q0, q1]))
    for q, mat in ((q0, a0_eff), (q1, a1_eff)):
        op_1q, dgp = synthesize_1q_op_from_matrix(mat, q)
        gp_tot += dgp
        if op_1q is not None:
            ops_3.append(op_1q)
    return ops_3, gp_tot


def _eval_2q_block_unitary(block: list[BohrOp], q0: int, q1: int) -> np.ndarray:
    u = np.eye(4, dtype=np.complex128)
    swap_mat = gate_matrix_2q("swap")
    for op in block:
        if len(op.qubits) == 1:
            m1 = gate_matrix_1q(op.op, op.params, op.metadata)
            m4 = np.kron(m1, np.eye(2, dtype=np.complex128)) if op.qubits[0] == q0 else np.kron(np.eye(2, dtype=np.complex128), m1)
            u = m4 @ u
        elif len(op.qubits) == 2:
            m2 = gate_matrix_2q(op.op, op.params, op.metadata)
            if op.qubits[0] == q0 and op.qubits[1] == q1:
                u = m2 @ u
            else:
                u = (swap_mat @ m2 @ swap_mat) @ u
    return u


def run_su4_consolidate(prog: BohrProgram) -> tuple[BohrProgram, bool]:
    """
    Consolidate contiguous 2-qubit subcircuits on the same qubit pair `(q0, q1)`
    whenever Cartan KAK decomposition strictly reduces the 2-qubit gate count
    (e.g., product unitary -> 0 CXs, 2-CX class -> 2 CXs, >= 4 2Q gates -> <= 3 CXs)
    or expands an explicit `su4` node.
    """
    ops = [op.copy() for op in prog.topological_ops(include_alloc=False)]
    if len(ops) < 2 and not any(op.op == "su4" for op in ops):
        return prog, False

    changed = False
    global_phase = prog.global_phase
    new_ops: list[BohrOp] = []

    i = 0
    n = len(ops)
    while i < n:
        op = ops[i]
        if op.op in NON_UNITARY_OPS or op.metadata.get("condition") or len(op.qubits) != 2:
            new_ops.append(op)
            i += 1
            continue

        q0, q1 = op.qubits[0], op.qubits[1]
        pair_set = {q0, q1}
        # Collect contiguous operations that act ONLY on subset of {q0, q1}
        j = i
        two_q_count = 0
        has_su4 = False
        while j < n:
            jop = ops[j]
            if jop.op in NON_UNITARY_OPS or jop.metadata.get("condition"):
                break
            if set(jop.qubits).issubset(pair_set):
                if len(jop.qubits) == 2:
                    two_q_count += 1
                    if jop.op == "su4":
                        has_su4 = True
                j += 1
            else:
                break

        block = ops[i:j]
        if two_q_count >= 2 or has_su4:
            u4 = _eval_2q_block_unitary(block, q0, q1)
            synth_ops, dgp = synthesize_cartan_to_cx_ops(u4, q0, q1)
            synth_2q = sum(1 for sop in synth_ops if len(sop.qubits) == 2)
            if has_su4 or synth_2q < two_q_count:
                new_ops.extend(synth_ops)
                global_phase += dgp
                changed = True
                i = j
                continue

        new_ops.append(op)
        i += 1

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
