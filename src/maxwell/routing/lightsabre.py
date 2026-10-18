"""16-Trial Parallel LightSABRE Routing and Post-Routing KAK Consolidation."""

from __future__ import annotations

import itertools
import math
import random
from collections import deque
from dataclasses import dataclass

import numpy as np

from bohr.ir import BohrOp, BohrProgram, gate_matrix_1q, gate_matrix_2q
from maxwell.placement.vf2_layout import select_initial_layout
from maxwell.registry.loader import ChipRecord


@dataclass
class RoutingResult:
    """Output of LightSABRE physical routing."""

    routed_ops: list[BohrOp]
    initial_layout: list[int]
    final_layout: list[int]
    swap_count: int
    fused_swap_count: int
    is_vf2_exact: bool


def _compute_distance_matrices(
    chip: ChipRecord,
    max_phys_qubits: int = 256,
) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], float], dict[int, list[int]]]:
    """Compute shortest-path hop distance and calibration-weighted distance on chip."""
    valid_q = chip.get_valid_qubits()
    if len(valid_q) > max_phys_qubits:
        valid_q = valid_q[:max_phys_qubits]
    adj: dict[int, list[int]] = {q: [] for q in valid_q}
    for u, v in chip.get_coupling_edges():
        if u in adj and v in adj:
            if v not in adj[u]:
                adj[u].append(v)
            if u not in adj[v]:
                adj[v].append(u)

    hop_dist: dict[tuple[int, int], int] = {}
    cal_dist: dict[tuple[int, int], float] = {}

    for src in valid_q:
        hop_dist[(src, src)] = 0
        cal_dist[(src, src)] = 0.0
        q_bfs: deque[int] = deque([src])
        while q_bfs:
            curr = q_bfs.popleft()
            d_curr = hop_dist[(src, curr)]
            c_curr = cal_dist[(src, curr)]
            for nb in adj.get(curr, []):
                step_err = chip.edge_error_2q(curr, nb)
                step_cost = 1.0 - 20.0 * math.log(max(1e-9, 1.0 - step_err))
                if (src, nb) not in hop_dist:
                    hop_dist[(src, nb)] = d_curr + 1
                    cal_dist[(src, nb)] = c_curr + step_cost
                    q_bfs.append(nb)
                elif d_curr + 1 == hop_dist[(src, nb)] and c_curr + step_cost < cal_dist[(src, nb)]:
                    cal_dist[(src, nb)] = c_curr + step_cost

    return hop_dist, cal_dist, adj


def _run_single_sabre_trial(
    ops: list[BohrOp],
    initial_layout: list[int],
    chip: ChipRecord,
    hop_dist: dict[tuple[int, int], int],
    cal_dist: dict[tuple[int, int], float],
    adj: dict[int, list[int]],
    seed: int,
    w_ext: float = 0.5,
    gamma: float = 0.7,
) -> tuple[list[BohrOp], list[int], int]:
    """Execute one trial of LightSABRE with extended-set lookahead and decay."""
    rng = random.Random(seed)
    n_logical = len(initial_layout)
    # log_to_phys[l] = p
    log_to_phys = list(initial_layout)
    # phys_to_log[p] = l (or -1 if unmapped ancilla physical qubit)
    phys_to_log: dict[int, int] = {q: -1 for q in chip.get_valid_qubits()}
    for l_idx, p_idx in enumerate(log_to_phys):
        phys_to_log[p_idx] = l_idx

    allocated_phys = set(initial_layout)
    if len(allocated_phys) >= 2 and chip.topology != "all_to_all":
        sub_adj: dict[int, list[int]] = {
            p: [nb for nb in adj.get(p, []) if nb in allocated_phys]
            for p in allocated_phys
        }
        sub_hop: dict[tuple[int, int], int] = {}
        sub_cal: dict[tuple[int, int], float] = {}
        for src in allocated_phys:
            sub_hop[(src, src)] = 0
            sub_cal[(src, src)] = 0.0
            q_bfs: deque[int] = deque([src])
            while q_bfs:
                curr = q_bfs.popleft()
                d_curr = sub_hop[(src, curr)]
                c_curr = sub_cal[(src, curr)]
                for nb in sub_adj.get(curr, []):
                    step_err = chip.edge_error_2q(curr, nb)
                    step_cost = 1.0 - 20.0 * math.log(max(1e-9, 1.0 - step_err))
                    if (src, nb) not in sub_hop:
                        sub_hop[(src, nb)] = d_curr + 1
                        sub_cal[(src, nb)] = c_curr + step_cost
                        q_bfs.append(nb)
                    elif (
                        d_curr + 1 == sub_hop[(src, nb)]
                        and c_curr + step_cost < sub_cal[(src, nb)]
                    ):
                        sub_cal[(src, nb)] = c_curr + step_cost
        if len(sub_hop) == len(allocated_phys) * len(allocated_phys):
            adj = sub_adj
            hop_dist = sub_hop
            cal_dist = sub_cal

    # Build dependency lists per logical qubit so we preserve exact topological causal order
    # An op i is ready when all earlier ops sharing any qubit or classical bit have executed.
    n_ops = len(ops)
    preds: list[set[int]] = [set() for _ in range(n_ops)]
    succs: list[ list[int] ] = [[] for _ in range(n_ops)]
    last_on_qubit: dict[int, int] = {}
    last_on_clbit: dict[int, int] = {}

    for i, op in enumerate(ops):
        # Barrier, measure, reset, and conditional ops act as routing fences across all wires
        # so SWAPs never cross measurement/feedforward boundaries and terminal measurements stay at the end.
        if op.gate in ("barrier", "measure", "reset") or op.condition_bit is not None:
            for prev_i in last_on_qubit.values():
                if prev_i != i and prev_i not in preds[i]:
                    preds[i].add(prev_i)
                    succs[prev_i].append(i)
            for b in op.clbits:
                if b in last_on_clbit:
                    p_i = last_on_clbit[b]
                    if p_i != i and p_i not in preds[i]:
                        preds[i].add(p_i)
                        succs[p_i].append(i)
                last_on_clbit[b] = i
            if op.condition_bit is not None and op.condition_bit in last_on_clbit:
                p_i = last_on_clbit[op.condition_bit]
                if p_i != i and p_i not in preds[i]:
                    preds[i].add(p_i)
                    succs[p_i].append(i)
            for q in range(n_logical):
                last_on_qubit[q] = i
            continue

        for q in op.qubits:
            qi = q.index
            if qi in last_on_qubit:
                p_i = last_on_qubit[qi]
                if p_i not in preds[i]:
                    preds[i].add(p_i)
                    succs[p_i].append(i)
            last_on_qubit[qi] = i

    rem_preds = [len(p) for p in preds]
    front_layer: set[int] = {i for i in range(n_ops) if rem_preds[i] == 0}
    executed: set[int] = set()
    routed_ops: list[BohrOp] = []
    swap_count = 0
    last_2q_edge: tuple[int, int] | None = None

    decay: dict[int, float] = {q: 1.0 for q in chip.get_valid_qubits()}

    def make_phys_op(op: BohrOp, p_indices: list[int]) -> BohrOp:
        from bohr.ir import QubitSSA

        return BohrOp(
            gate=op.gate,
            qubits=tuple(QubitSSA(index=p, version=0) for p in p_indices),
            params=op.params,
            clbits=op.clbits,
            condition_bit=op.condition_bit,
            condition_val=op.condition_val,
            unitary_matrix=op.unitary_matrix,
            metadata=dict(op.metadata),
        )

    def make_swap_op(pa: int, pb: int) -> BohrOp:
        from bohr.ir import QubitSSA

        return BohrOp(
            gate="swap",
            qubits=(QubitSSA(index=pa, version=0), QubitSSA(index=pb, version=0)),
        )

    def apply_swap(pa: int, pb: int) -> None:
        nonlocal swap_count, last_2q_edge
        routed_ops.append(make_swap_op(pa, pb))
        swap_count += 1
        last_2q_edge = (min(pa, pb), max(pa, pb))
        la = phys_to_log.get(pa, -1)
        lb = phys_to_log.get(pb, -1)
        phys_to_log[pa] = lb
        phys_to_log[pb] = la
        if la >= 0:
            log_to_phys[la] = pb
        if lb >= 0:
            log_to_phys[lb] = pa
        decay[pa] = decay.get(pa, 1.0) + 0.001
        decay[pb] = decay.get(pb, 1.0) + 0.001

    safety_steps = 0
    while len(executed) < n_ops:
        safety_steps += 1
        if safety_steps > n_ops * 200 + 1000:
            break

        # Execute all gates in front_layer that are executable on current physical layout
        progress = True
        while progress:
            progress = False
            for op_idx in sorted(list(front_layer)):
                op = ops[op_idx]
                if len(op.qubits) <= 1:
                    p_list = [log_to_phys[q.index] for q in op.qubits]
                    routed_ops.append(make_phys_op(op, p_list))
                    front_layer.remove(op_idx)
                    executed.add(op_idx)
                    for s_idx in succs[op_idx]:
                        rem_preds[s_idx] -= 1
                        if rem_preds[s_idx] == 0:
                            front_layer.add(s_idx)
                    progress = True
                elif len(op.qubits) == 2:
                    u, v = op.qubits[0].index, op.qubits[1].index
                    pu, pv = log_to_phys[u], log_to_phys[v]
                    if pv in adj.get(pu, []):
                        routed_ops.append(make_phys_op(op, [pu, pv]))
                        last_2q_edge = (min(pu, pv), max(pu, pv))
                        front_layer.remove(op_idx)
                        executed.add(op_idx)
                        decay[pu] = 1.0
                        decay[pv] = 1.0
                        for s_idx in succs[op_idx]:
                            rem_preds[s_idx] -= 1
                            if rem_preds[s_idx] == 0:
                                front_layer.add(s_idx)
                        progress = True

        if len(executed) >= n_ops or not front_layer:
            break

        # All remaining ops in front_layer are 2Q ops whose physical qubits are not adjacent
        front_2q = [idx for idx in sorted(front_layer) if len(ops[idx].qubits) == 2]
        if not front_2q:
            break

        # Build extended lookahead set E_ext (up to 16 upcoming 2Q ops)
        ext_set: list[tuple[int, int, int]] = []
        bfs_ext: deque[tuple[int, int]] = deque((idx, 1) for idx in front_2q)
        seen_ext: set[int] = set(front_2q)
        while bfs_ext and len(ext_set) < 16:
            curr_idx, layer_d = bfs_ext.popleft()
            for s_idx in succs[curr_idx]:
                if s_idx not in seen_ext:
                    seen_ext.add(s_idx)
                    if len(ops[s_idx].qubits) == 2:
                        ext_set.append(
                            (ops[s_idx].qubits[0].index, ops[s_idx].qubits[1].index, layer_d)
                        )
                        if layer_d < 6:
                            bfs_ext.append((s_idx, layer_d + 1))
                    else:
                        bfs_ext.append((s_idx, layer_d))

        # Candidate SWAPs: all physical edges touching any physical qubit in front_2q
        active_phys: set[int] = set()
        for idx in front_2q:
            active_phys.add(log_to_phys[ops[idx].qubits[0].index])
            active_phys.add(log_to_phys[ops[idx].qubits[1].index])

        candidate_swaps: list[tuple[int, int]] = []
        seen_cand: set[tuple[int, int]] = set()
        for pa in sorted(active_phys):
            for pb in adj.get(pa, []):
                pair = (min(pa, pb), max(pa, pb))
                if pair not in seen_cand:
                    seen_cand.add(pair)
                    candidate_swaps.append(pair)

        if not candidate_swaps:
            break

        # Evaluate LightSABRE heuristic score for each candidate SWAP
        best_swap: tuple[int, int] | None = None
        best_score = float("inf")
        best_strictly_reduces = False

        # Current minimum hop distance among front_2q
        min_front_hops = min(
            hop_dist.get(
                (log_to_phys[ops[idx].qubits[0].index], log_to_phys[ops[idx].qubits[1].index]),
                999,
            )
            for idx in front_2q
        )

        for pa, pb in candidate_swaps:
            # Hypothetically swap pa and pb
            la = phys_to_log.get(pa, -1)
            lb = phys_to_log.get(pb, -1)

            def mapped(
                l_q: int,
                _la: int = la,
                _lb: int = lb,
                _pa: int = pa,
                _pb: int = pb,
            ) -> int:
                if l_q == _la:
                    return _pb
                if l_q == _lb:
                    return _pa
                return log_to_phys[l_q]

            f_cost = 0.0
            new_min_hops = 999
            for idx in front_2q:
                u, v = ops[idx].qubits[0].index, ops[idx].qubits[1].index
                mpu, mpv = mapped(u), mapped(v)
                f_cost += cal_dist.get((mpu, mpv), 100.0)
                h_uv = hop_dist.get((mpu, mpv), 999)
                if h_uv < new_min_hops:
                    new_min_hops = h_uv
            f_cost /= len(front_2q)

            e_cost = 0.0
            if ext_set:
                for u, v, ld in ext_set:
                    mpu, mpv = mapped(u), mapped(v)
                    e_cost += (gamma**ld) * cal_dist.get((mpu, mpv), 100.0)
                e_cost = w_ext * (e_cost / len(ext_set))

            dec_factor = max(decay.get(pa, 1.0), decay.get(pb, 1.0))
            swap_err = 3.0 * chip.edge_error_2q(pa, pb)
            noise = rng.uniform(0.0, 1e-4) if seed > 0 else 0.0
            kak_bonus = -0.25 if (min(pa, pb), max(pa, pb)) == last_2q_edge else 0.0
            score = dec_factor * (f_cost + e_cost) + swap_err + noise + kak_bonus

            reduces = new_min_hops < min_front_hops
            if (reduces and not best_strictly_reduces) or (
                reduces == best_strictly_reduces and score < best_score
            ):
                best_strictly_reduces = reduces
                best_score = score
                best_swap = (pa, pb)

        if best_swap is None:
            best_swap = candidate_swaps[0]
        apply_swap(best_swap[0], best_swap[1])

    return routed_ops, log_to_phys, swap_count


def _consolidate_post_routing_kak(
    routed_ops: list[BohrOp],
) -> tuple[list[BohrOp], int]:
    """Fuse routed `swap` gates with adjacent 2Q gates on the same physical edge into `su4`.

    Returns `(consolidated_ops, fused_swap_count)`.
    """
    ops = list(routed_ops)
    n = len(ops)
    used = [False] * n
    result: list[BohrOp] = []
    fused_swaps = 0

    for i in range(n):
        if used[i]:
            continue
        op = ops[i]
        if len(op.qubits) != 2 or op.condition_bit is not None:
            used[i] = True
            result.append(op)
            continue

        pa, pb = op.qubits[0].index, op.qubits[1].index
        pair_set = {pa, pb}

        # Collect contiguous 1Q and 2Q gates on {pa, pb}
        block_indices = [i]
        num_swaps_in_block = 1 if op.gate == "swap" else 0
        num_other_2q_in_block = 0 if op.gate == "swap" else 1

        for j in range(i + 1, n):
            if used[j]:
                continue
            cand = ops[j]
            if cand.gate in ("measure", "reset", "barrier", "nop") or cand.condition_bit is not None:
                if any(q.index in pair_set for q in cand.qubits) or cand.gate == "barrier":
                    break
                continue
            cand_qs = {q.index for q in cand.qubits}
            if cand_qs.issubset(pair_set):
                block_indices.append(j)
                if len(cand.qubits) == 2:
                    if cand.gate == "swap":
                        num_swaps_in_block += 1
                    else:
                        num_other_2q_in_block += 1
            elif cand_qs.intersection(pair_set):
                # Overlaps with an external wire -> stop block on {pa, pb}
                break

        # Fuse if the block contains at least 2 two-qubit gates on the same edge
        if (num_swaps_in_block + num_other_2q_in_block) >= 2:
            u_total = np.eye(4, dtype=np.complex128)
            i2 = np.eye(2, dtype=np.complex128)
            swap_mat = np.array(
                [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
                dtype=np.complex128,
            )
            can_fuse = True
            for idx in block_indices:
                bop = ops[idx]
                if len(bop.qubits) == 1:
                    m1 = gate_matrix_1q(bop.gate, bop.params, bop.unitary_matrix)
                    if m1 is None:
                        can_fuse = False
                        break
                    local = np.kron(m1, i2) if bop.qubits[0].index == pa else np.kron(i2, m1)
                    u_total = local @ u_total
                elif len(bop.qubits) == 2:
                    m2 = gate_matrix_2q(bop.gate, bop.params, bop.unitary_matrix)
                    if m2 is None:
                        can_fuse = False
                        break
                    if bop.qubits[0].index == pb and bop.qubits[1].index == pa:
                        m2 = swap_mat @ m2 @ swap_mat
                    u_total = m2 @ u_total

            if can_fuse:
                for idx in block_indices:
                    used[idx] = True
                fused_swaps += num_swaps_in_block
                from bohr.ir import QubitSSA

                result.append(
                    BohrOp(
                        gate="su4",
                        qubits=(QubitSSA(index=pa, version=0), QubitSSA(index=pb, version=0)),
                        unitary_matrix=u_total,
                        metadata={"fused_swaps": num_swaps_in_block},
                    )
                )
                continue

        used[i] = True
        result.append(op)

    return result, fused_swaps


def route_lightsabre(
    program: BohrProgram,
    chip: ChipRecord,
    opt_level: int = 2,
    num_trials: int = 16,
) -> RoutingResult:
    """Route a logical BohrProgram onto physical qubits of `chip` via 16-trial LightSABRE."""
    initial_layout, is_vf2 = select_initial_layout(program, chip, opt_level=opt_level)

    # Fast path 1: All-to-All connectivity requires 0 SWAPs
    if chip.topology == "all_to_all":
        from bohr.ir import QubitSSA

        routed_ops: list[BohrOp] = []
        for op in program.ops:
            routed_ops.append(
                BohrOp(
                    gate=op.gate,
                    qubits=tuple(
                        QubitSSA(index=initial_layout[q.index], version=0) for q in op.qubits
                    ),
                    params=op.params,
                    clbits=op.clbits,
                    condition_bit=op.condition_bit,
                    condition_val=op.condition_val,
                    unitary_matrix=op.unitary_matrix,
                    metadata=dict(op.metadata),
                )
            )
        if opt_level >= 3:
            routed_ops, fused = _consolidate_post_routing_kak(routed_ops)
        else:
            fused = 0
        return RoutingResult(
            routed_ops=routed_ops,
            initial_layout=list(initial_layout),
            final_layout=list(initial_layout),
            swap_count=0,
            fused_swap_count=fused,
            is_vf2_exact=True,
        )

    # Fast path 2: VF2 exact 0-SWAP subgraph isomorphism
    if is_vf2:
        from bohr.ir import QubitSSA

        routed_ops = []
        for op in program.ops:
            routed_ops.append(
                BohrOp(
                    gate=op.gate,
                    qubits=tuple(
                        QubitSSA(index=initial_layout[q.index], version=0) for q in op.qubits
                    ),
                    params=op.params,
                    clbits=op.clbits,
                    condition_bit=op.condition_bit,
                    condition_val=op.condition_val,
                    unitary_matrix=op.unitary_matrix,
                    metadata=dict(op.metadata),
                )
            )
        if opt_level >= 3:
            routed_ops, fused = _consolidate_post_routing_kak(routed_ops)
        else:
            fused = 0
        return RoutingResult(
            routed_ops=routed_ops,
            initial_layout=list(initial_layout),
            final_layout=list(initial_layout),
            swap_count=0,
            fused_swap_count=fused,
            is_vf2_exact=True,
        )

    hop_dist, cal_dist, adj = _compute_distance_matrices(
        chip, max_phys_qubits=max(256, program.num_qubits * 4)
    )

    # Multi-trial LightSABRE routing across 16 trials (8 calibrated + 8 randomized seeds)
    trials = 1 if opt_level == 0 else (4 if opt_level == 1 else num_trials)
    best_ops: list[BohrOp] | None = None
    best_init = list(initial_layout)
    best_final = list(initial_layout)
    best_swaps = 999999
    best_fused_swaps = 0
    best_key: tuple[int, int, int] = (999999, 999999, 999999)

    valid_phys = chip.get_valid_qubits()
    n_logical = program.num_qubits
    small_perms: list[tuple[int, ...]] = (
        list(itertools.permutations(initial_layout)) if 2 <= n_logical <= 4 else []
    )

    for t in range(trials):
        if t == 0:
            seed_layout = list(initial_layout)
        elif small_perms and t < len(small_perms):
            seed_layout = list(small_perms[t])
        elif t < 8 and len(valid_phys) >= n_logical:
            # Perturb initial layout around high-centrality connected components
            rng = random.Random(1000 + t)
            seed_layout = list(initial_layout)
            if n_logical >= 2:
                i1, i2 = rng.sample(range(n_logical), 2)
                seed_layout[i1], seed_layout[i2] = seed_layout[i2], seed_layout[i1]
        else:
            # Connected BFS subgraph from a random starting physical qubit
            rng = random.Random(2000 + t)
            start_p = rng.choice(valid_phys)
            bfs_order: list[int] = []
            visited_p: set[int] = {start_p}
            q_bfs: deque[int] = deque([start_p])
            while q_bfs and len(bfs_order) < n_logical:
                curr = q_bfs.popleft()
                bfs_order.append(curr)
                nbs = list(adj.get(curr, []))
                rng.shuffle(nbs)
                for nb in nbs:
                    if nb not in visited_p:
                        visited_p.add(nb)
                        q_bfs.append(nb)
            for p in valid_phys:
                if len(bfs_order) >= n_logical:
                    break
                if p not in visited_p:
                    bfs_order.append(p)
            seed_layout = bfs_order[:n_logical]

        r_ops, fin_layout, swaps = _run_single_sabre_trial(
            program.ops,
            seed_layout,
            chip,
            hop_dist,
            cal_dist,
            adj,
            seed=t,
        )
        if opt_level >= 3:
            cand_ops, cand_fused = _consolidate_post_routing_kak(r_ops)
            cand_key = (swaps - cand_fused, swaps, len(cand_ops))
        else:
            cand_ops, cand_fused = r_ops, 0
            cand_key = (swaps, swaps, len(r_ops))

        if best_ops is None or cand_key < best_key:
            best_ops = cand_ops
            best_init = seed_layout
            best_final = fin_layout
            best_swaps = swaps
            best_fused_swaps = cand_fused
            best_key = cand_key
            if swaps == 0:
                break

    assert best_ops is not None

    return RoutingResult(
        routed_ops=best_ops,
        initial_layout=best_init,
        final_layout=best_final,
        swap_count=best_swaps,
        fused_swap_count=best_fused_swaps,
        is_vf2_exact=False,
    )
