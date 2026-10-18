"""VF2PostLayout subgraph isomorphism zero-SWAP placement pass."""

from __future__ import annotations

import math

import rustworkx as rx

from bohr.ir import BohrProgram
from maxwell.placement.greedy_seed import compute_greedy_layout, extract_interaction_weights
from maxwell.registry.loader import ChipRecord


def _qubit_quality_cost(chip: ChipRecord, p: int) -> float:
    """Single-qubit readout + 1Q gate + T2 dephasing cost for physical qubit `p`."""
    ro = min(0.49, max(0.0, chip.qubit_readout_error(p)))
    e1 = min(0.49, max(0.0, chip.qubit_1q_error(p)))
    t2 = max(1.0, chip.qubit_t2_us(p))
    return -math.log(1.0 - ro) + 4.0 * e1 + (0.08 / t2)


def find_vf2_zero_swap_layout(
    program: BohrProgram,
    chip: ChipRecord,
    max_nodes: int = 24,
    max_candidates: int = 4096,
) -> list[int] | None:
    """Attempt to find an exact zero-SWAP subgraph isomorphism via VF2.

    Returns the highest-fidelity physical layout `[p_0, ..., p_{N-1}]` if the logical
    interaction graph embeds directly into `chip`, or `None` if no zero-SWAP embedding exists.
    """
    n_logical = program.num_qubits
    if n_logical == 0:
        return []
    if n_logical > max_nodes or chip.contiguous_qubits or chip.topology == "all_to_all":
        return None

    valid_phys = chip.get_valid_qubits()
    if n_logical > len(valid_phys):
        return None

    weights = extract_interaction_weights(program)
    if not weights:
        ranked = sorted(valid_phys, key=lambda p: _qubit_quality_cost(chip, p))
        return ranked[:n_logical]

    # Separate active (degree > 0) logical qubits from isolated (degree == 0) logical qubits
    # so VF2 does not waste candidates permuting isolated qubits across all unused physical nodes.
    active_logical_set: set[int] = set()
    log_node_weight: dict[int, float] = {}
    for (u, v), w in weights.items():
        active_logical_set.add(u)
        active_logical_set.add(v)
        log_node_weight[u] = log_node_weight.get(u, 0.0) + w
        log_node_weight[v] = log_node_weight.get(v, 0.0) + w
    active_logical = sorted(active_logical_set)
    isolated_logical = [q for q in range(n_logical) if q not in active_logical_set]

    # Build undirected physical graph ordered by best incident 2Q error + qubit quality
    phys_set = set(valid_phys)
    best_inc_2q: dict[int, float] = {p: 0.25 for p in valid_phys}
    for u, v in chip.get_coupling_edges():
        if u in phys_set and v in phys_set:
            err = chip.edge_error_2q(u, v)
            if err < best_inc_2q[u]:
                best_inc_2q[u] = err
            if err < best_inc_2q[v]:
                best_inc_2q[v] = err

    ordered_phys = sorted(
        valid_phys,
        key=lambda p: (best_inc_2q[p] + 0.5 * _qubit_quality_cost(chip, p), p),
    )

    phys_graph: rx.PyGraph = rx.PyGraph()
    phys_to_node: dict[int, int] = {}
    node_to_phys: dict[int, int] = {}
    for p in ordered_phys:
        nid = phys_graph.add_node(p)
        phys_to_node[p] = nid
        node_to_phys[nid] = p

    seen_phys_edges: set[tuple[int, int]] = set()
    for u, v in chip.get_coupling_edges():
        if u in phys_set and v in phys_set:
            pair = (min(u, v), max(u, v))
            if pair not in seen_phys_edges:
                seen_phys_edges.add(pair)
                phys_graph.add_edge(phys_to_node[pair[0]], phys_to_node[pair[1]], None)

    # Build logical interaction graph over active_logical only
    log_graph: rx.PyGraph = rx.PyGraph()
    log_to_sub: dict[int, int] = {}
    sub_to_log: dict[int, int] = {}
    for q in active_logical:
        sid = log_graph.add_node(q)
        log_to_sub[q] = sid
        sub_to_log[sid] = q
    for (u, v) in weights:
        log_graph.add_edge(log_to_sub[u], log_to_sub[v], None)

    mappings = rx.graph_vf2_mapping(
        phys_graph,
        log_graph,
        subgraph=True,
        induced=False,
    )

    dur_2q_us = float(chip.calibration.gate_durations_ns.get("2q", 68.0)) / 1000.0
    best_active_map: dict[int, int] | None = None
    best_cost = float("inf")

    for idx, mapping in enumerate(mappings):
        if idx >= max_candidates:
            break
        inv_map = {sub_to_log[sub_id]: node_to_phys[phys_id] for phys_id, sub_id in mapping.items()}
        if len(inv_map) < len(active_logical):
            continue
        cost = 0.0
        for (u, v), w in weights.items():
            pu, pv = inv_map[u], inv_map[v]
            err = chip.edge_error_2q(pu, pv)
            if chip.directed_2q and not chip.is_edge_legal(pu, pv):
                err = min(0.49, err * 1.05)
            cost += -w * math.log(max(1e-9, 1.0 - err))
        for u in active_logical:
            pu = inv_map[u]
            w_u = log_node_weight.get(u, 1.0)
            cost += _qubit_quality_cost(chip, pu) + (w_u * dur_2q_us) / max(1.0, chip.qubit_t2_us(pu))
        if cost < best_cost:
            best_cost = cost
            best_active_map = inv_map

    if best_active_map is None:
        return None

    used_phys = set(best_active_map.values())
    unused_ranked = [
        p for p in sorted(valid_phys, key=lambda q: _qubit_quality_cost(chip, q)) if p not in used_phys
    ]
    for q_iso, p_iso in zip(isolated_logical, unused_ranked, strict=False):
        best_active_map[q_iso] = p_iso

    return [best_active_map[q] for q in range(n_logical)]


def select_initial_layout(
    program: BohrProgram,
    chip: ChipRecord,
    opt_level: int = 2,
) -> tuple[list[int], bool]:
    """Select initial physical layout `(layout, is_vf2_exact)`.

    At `-O1` and above, tries `VF2PostLayout` (`maxNodes = 24`) first for exact 0-SWAP
    subgraph isomorphism, falling back to `compute_greedy_layout`.
    """
    if opt_level >= 1:
        vf2 = find_vf2_zero_swap_layout(program, chip)
        if vf2 is not None:
            return vf2, True
    return compute_greedy_layout(program, chip), False
