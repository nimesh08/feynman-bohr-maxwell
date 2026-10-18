"""Calibration-aware greedy seed initial placement for Maxwell."""

from __future__ import annotations

from collections import defaultdict

from bohr.ir import BohrProgram
from maxwell.registry.loader import ChipRecord


def extract_interaction_weights(program: BohrProgram) -> dict[tuple[int, int], float]:
    """Compute logical pair interaction weights (favoring earlier layers)."""
    weights: dict[tuple[int, int], float] = defaultdict(float)
    step = 0
    for op in program.ops:
        if len(op.qubits) >= 2:
            step += 1
            decay = 1.0 / (1.0 + 0.05 * step)
            for i in range(len(op.qubits)):
                for j in range(i + 1, len(op.qubits)):
                    u, v = op.qubits[i].index, op.qubits[j].index
                    pair = (min(u, v), max(u, v))
                    weights[pair] += 1.0 + decay
    return dict(weights)


def compute_greedy_layout(program: BohrProgram, chip: ChipRecord) -> list[int]:
    """Place logical qubits 0..N-1 onto physical qubits of `chip`.

    Respects `missing_qubits`, `missing_edges`, and `contiguous_qubits`.
    """
    n_logical = program.num_qubits
    valid_phys = chip.get_valid_qubits()
    if n_logical > len(valid_phys):
        raise ValueError(
            f"Program requires {n_logical} logical qubits, but chip '{chip.name}' "
            f"only has {len(valid_phys)} available physical qubits (W9)."
        )

    if chip.contiguous_qubits or chip.topology == "all_to_all":
        # Contiguous physical registers $0..$N-1
        return valid_phys[:n_logical]

    weights = extract_interaction_weights(program)
    if not weights:
        return valid_phys[:n_logical]

    adj: dict[int, list[int]] = defaultdict(list)
    for u, v in chip.get_coupling_edges():
        if v not in adj[u]:
            adj[u].append(v)
        if u not in adj[v]:
            adj[v].append(u)

    # Sort physical edges by lowest 2Q gate error and highest degree centrality
    edges = chip.get_coupling_edges()
    if not edges:
        return valid_phys[:n_logical]

    def _q_cost(p: int) -> float:
        return (
            0.25 * chip.qubit_readout_error(p)
            + chip.qubit_1q_error(p)
            + 0.02 / max(1.0, chip.qubit_t2_us(p))
        )

    best_edge = min(
        edges,
        key=lambda e: (
            chip.edge_error_2q(e[0], e[1]) + _q_cost(e[0]) + _q_cost(e[1]),
            -(len(adj[e[0]]) + len(adj[e[1]])),
        ),
    )

    sorted_pairs = sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))
    layout: dict[int, int] = {}
    used_phys: set[int] = set()

    # Seed heaviest logical pair onto best physical edge
    first_u, first_v = sorted_pairs[0][0]
    layout[first_u] = best_edge[0]
    layout[first_v] = best_edge[1]
    used_phys.add(best_edge[0])
    used_phys.add(best_edge[1])

    # Greedily place remaining logical qubits with highest interaction to already-placed qubits
    while len(layout) < n_logical:
        unplaced = [q for q in range(n_logical) if q not in layout]
        # Pick unplaced qubit with strongest coupling to placed qubits
        best_q = max(
            unplaced,
            key=lambda q: sum(
                weights.get((min(q, p), max(q, p)), 0.0) for p in layout
            ),
        )
        # Candidate physical qubits adjacent to already-used physical qubits
        frontier_phys: list[int] = []
        for l_placed, p_placed in layout.items():
            if weights.get((min(best_q, l_placed), max(best_q, l_placed)), 0.0) > 0:
                for nb in adj.get(p_placed, []):
                    if nb not in used_phys and nb not in frontier_phys:
                        frontier_phys.append(nb)

        if not frontier_phys:
            for p_placed in used_phys:
                for nb in adj.get(p_placed, []):
                    if nb not in used_phys and nb not in frontier_phys:
                        frontier_phys.append(nb)

        if not frontier_phys:
            frontier_phys = [p for p in valid_phys if p not in used_phys]

        # Score candidate physical qubits by weighted error to neighbors + qubit readout/coherence
        def score_phys(cand_p: int, bq: int = best_q) -> float:
            cost = _q_cost(cand_p)
            for l_placed, p_placed in layout.items():
                w = weights.get((min(bq, l_placed), max(bq, l_placed)), 0.0)
                if w > 0:
                    if cand_p in adj.get(p_placed, []):
                        cost += w * chip.edge_error_2q(cand_p, p_placed)
                    else:
                        cost += w * 0.15
            return cost - 1e-5 * len(adj.get(cand_p, []))

        chosen_p = min(frontier_phys, key=score_phys)
        layout[best_q] = chosen_p
        used_phys.add(chosen_p)

    return [layout[q] for q in range(n_logical)]
