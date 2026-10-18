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

    # Verify global phase alignment against original u
    xx = np.array([[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]], dtype=np.complex128)
    yy = np.array([[0, 0, 0, -1], [0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0]], dtype=np.complex128)
    zz = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.complex128)
    # exp(i (cx XX + cy YY + cz ZZ))
    a_cartan = _MAGIC @ np.diag(d_vec) @ _MAGIC_DAG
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
    # Build the circuit for (a0 kron a1) @ exp(i(x XX + y YY + z ZZ)) @ (b0 kron b1):
    # Note that in chronological order, (b0 kron b1) acts first, then exp(i(x XX + y YY + z ZZ)), then (a0 kron a1).
    # Furthermore, using the Vatan-Williams 3-CX identity:
    # exp(i(x XX + y YY + z ZZ)) = exp(-i*pi/4) * (I kron H) @ CX(0,1) @ (Rx(pi/2 - 2x) kron Rz(2z)) @ CX(0,1)
    # Let's use the exact 2-CX identity for exp(i(x XX + z ZZ)) = CX(0,1) (Rx(-2x) kron Rz(-2z)) CX(0,1)
    # and for y != 0, we can either decompose exp(i y YY) or use the exact Vatan-Williams 3-CX decomposition!
    # Wait: let's check the exact Vatan-Williams 3-CX identity:
    # Let N(x, y, z) = exp(i(x XX + y YY + z ZZ)).
    # Using CX(0,1) and CX(1,0) = (H kron H) CX(0,1) (H kron H):
    # N(x, y, z) = exp(i*pi/4) * (Rz(pi/2) kron I) @ CX(1,0) @ (Rz(2z - pi/2) kron Ry(pi/2 - 2x)) @ CX(0,1) @ (I kron Ry(2y - pi/2)) @ CX(1,0) @ (I kron Rz(-pi/2))
    # Let's absorb the outer local 1Q gates of the 3-CX core directly into (a0, a1) and (b0, b1)!
    h_mat = gate_matrix_1q("h")
    rz_p = gate_matrix_1q("rz", [0.5 * math.pi])
    rz_m = gate_matrix_1q("rz", [-0.5 * math.pi])

    # Check if 2-CX suffices (when one of x, y, z is 0 mod pi/2)
    def wrap_half_pi(val: float) -> float:
        return (val + 0.25 * math.pi) % (0.5 * math.pi) - 0.25 * math.pi

    if abs(y) < 1e-9:
        # 2-CX exact: exp(i(x XX + z ZZ)) = CX(0,1) @ (Rx(-2x) kron Rz(-2z)) @ CX(0,1)
        ops_2: list[BohrOp] = []
        gp_tot = gp
        for q, mat in ((q0, b0), (q1, b1)):
            op_1q, dgp = synthesize_1q_op_from_matrix(mat, q)
            gp_tot += dgp
            if op_1q is not None:
                ops_2.append(op_1q)
        ops_2.append(BohrOp(op="cx", qubits=[q0, q1]))
        if abs(x) > 1e-9:
            ops_2.append(BohrOp(op="rx", qubits=[q0], params=[-2.0 * x]))
        if abs(z) > 1e-9:
            ops_2.append(BohrOp(op="rz", qubits=[q1], params=[-2.0 * z]))
        ops_2.append(BohrOp(op="cx", qubits=[q0, q1]))
        for q, mat in ((q0, a0), (q1, a1)):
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
