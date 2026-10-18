"""VF2PostLayout subgraph isomorphism zero-SWAP placement pass."""

from __future__ import annotations

import math

import rustworkx as rx

from bohr.ir import BohrProgram
from maxwell.placement.greedy_seed import compute_greedy_layout, extract_interaction_weights
from maxwell.registry.loader import ChipRecord


def find_vf2_zero_swap_layout(
    program: BohrProgram,
    chip: ChipRecord,
    max_nodes: int = 24,
    max_candidates: int = 64,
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

    weights = extract_interaction_weights(program)
    if not weights:
        return chip.get_valid_qubits()[:n_logical]

    # Build undirected physical graph (since directed_2q chips like OQC can reverse ECR on any coupled edge)
    valid_phys = chip.get_valid_qubits()
    phys_set = set(valid_phys)
    phys_graph: rx.PyGraph = rx.PyGraph()
    phys_to_node: dict[int, int] = {}
    node_to_phys: dict[int, int] = {}
    for p in valid_phys:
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

    # Build logical interaction graph
    log_graph: rx.PyGraph = rx.PyGraph()
    for q in range(n_logical):
        log_graph.add_node(q)
    for (u, v) in weights:
        log_graph.add_edge(u, v, None)

    mappings = rx.graph_vf2_mapping(
        phys_graph,
        log_graph,
        subgraph=True,
        induced=False,
    )

    best_layout: list[int] | None = None
    best_cost = float("inf")

    for idx, mapping in enumerate(mappings):
        if idx >= max_candidates:
            break
        # mapping is {phys_node_id: log_node_id}
        inv_map = {log_id: node_to_phys[phys_id] for phys_id, log_id in mapping.items()}
        if len(inv_map) < n_logical:
            continue
        cost = 0.0
        for (u, v), w in weights.items():
            pu, pv = inv_map[u], inv_map[v]
            err = chip.edge_error_2q(pu, pv)
            # Also slightly penalize if reverse direction is required on directed_2q
            if chip.directed_2q and not chip.is_edge_legal(pu, pv):
                err = min(0.49, err * 1.05)
            cost += -w * math.log(max(1e-9, 1.0 - err))
        if cost < best_cost:
            best_cost = cost
            best_layout = [inv_map[q] for q in range(n_logical)]

    return best_layout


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
