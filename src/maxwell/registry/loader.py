"""Maxwell Hardware Registry Loader and Topology Engine (schema_version: 2)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

REGISTRY_DIR = Path(__file__).parent
CHIPS_DIR = REGISTRY_DIR / "chips"
TOPOLOGIES_DIR = REGISTRY_DIR / "topologies"


@dataclass(frozen=True)
class CalibrationData:
    """Physical calibration and coherence parameters for a QPU."""

    t1_median_us: float = 150.0
    t1_per_qubit: dict[int, float] = field(default_factory=dict)
    t2_median_us: float = 120.0
    t2_per_qubit: dict[int, float] = field(default_factory=dict)
    gate_durations_ns: dict[str, float] = field(
        default_factory=lambda: {
            "1q": 32.0,
            "rz": 0.0,
            "2q": 68.0,
            "measure": 1000.0,
            "reset": 1200.0,
        }
    )
    error_1q_median: float = 2.5e-4
    error_2q_median: float = 1.5e-3
    error_readout_median: float = 1.0e-2
    per_edge_2q: dict[tuple[int, int], float] = field(default_factory=dict)
    error_1q_per_qubit: dict[int, float] = field(default_factory=dict)
    readout_per_qubit: dict[int, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ModalityPhysics:
    """Modality-specific physics extension parameters."""

    rydberg_blockade_radius_um: float | None = None
    atom_spacing_um: float = 4.5
    interaction_zones: int | None = None
    shuttle_latency_us: float | None = None
    heralded_2q_success_prob: float | None = None


@dataclass(frozen=True)
class SubmitConfig:
    """Cloud submission, dialect, and pricing contract for maxwell_submit."""

    provider: str
    adapter: str
    dialect: str
    device: str
    max_shots: int = 100000
    max_gates: int = 50000
    per_task_usd: float = 0.0
    per_shot_usd: float = 0.0
    per_minute_usd: float = 0.0
    options: dict[str, Any] = field(default_factory=dict)

    @property
    def pricing(self) -> SubmitConfig:
        return self


@dataclass
class ChipRecord:
    """Validated schema_version: 2 hardware profile record."""

    schema_version: int
    name: str
    vendor: str
    family: str
    modality: str
    status: str
    as_of: str
    source: str
    qubits: int
    topology: str
    directed_2q: bool
    missing_qubits: tuple[int, ...]
    missing_edges: tuple[tuple[int, int], ...]
    contiguous_qubits: bool
    index_base: int
    native_gates: tuple[str, ...]
    entangler: str
    secondary_entanglers: tuple[str, ...]
    basis: str
    virtual_z: str
    angle_unit: str
    angle_range: tuple[float, float] | None
    reset: bool
    mid_circuit_measure: bool
    feedforward: str
    terminal_measure_only: bool
    calibration: CalibrationData
    modality_physics: ModalityPhysics
    submit: SubmitConfig
    topology_verified: bool = True
    raw_data: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def id(self) -> str:
        return self.name

    @property
    def num_qubits(self) -> int:
        return self.qubits

    @property
    def topology_type(self) -> str:
        return self.topology

    @property
    def native_1q_gates(self) -> tuple[str, ...]:
        two_q = {
            self.entangler,
            *self.secondary_entanglers,
            "cx",
            "cz",
            "iswap",
            "sqrt_iswap",
            "syc",
            "ecr",
            "zz",
            "rxx",
            "rzz",
            "ms",
            "sqrt_swap",
            "swap",
        }
        return tuple(g for g in self.native_gates if g not in two_q)

    @property
    def native_2q_gates(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(g for g in (self.entangler, *self.secondary_entanglers) if g)
        )

    @property
    def default_dialect(self) -> str:
        return self.submit.dialect

    def get_valid_qubits(self) -> list[int]:
        """Return all active physical qubit indices (0-indexed internally)."""
        missing = set(self.missing_qubits)
        return [q for q in range(self.qubits) if q not in missing]

    def get_coupling_edges(self) -> list[tuple[int, int]]:
        """Return active physical coupling edges (0-indexed internally).

        If directed_2q is True, only returns legal directed arcs (u, v).
        If directed_2q is False, returns symmetric directed pairs (u, v) and (v, u).
        """
        raw_edges = load_topology_edges(self.topology, self.qubits, self.directed_2q)
        missing_q = set(self.missing_qubits)
        missing_e = set(self.missing_edges)
        if not self.directed_2q:
            for u, v in list(missing_e):
                missing_e.add((v, u))

        valid_edges: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for u, v in raw_edges:
            if u in missing_q or v in missing_q:
                continue
            if (u, v) in missing_e:
                continue
            if (u, v) not in seen:
                seen.add((u, v))
                valid_edges.append((u, v))
            if not self.directed_2q and (v, u) not in seen and (v, u) not in missing_e:
                seen.add((v, u))
                valid_edges.append((v, u))
        return valid_edges

    def get_undirected_edges(self) -> set[tuple[int, int]]:
        """Return set of (u, v) pairs where either (u, v) or (v, u) is coupled."""
        result: set[tuple[int, int]] = set()
        for u, v in self.get_coupling_edges():
            result.add((u, v))
            result.add((v, u))
        return result

    def is_edge_legal(self, u: int, v: int) -> bool:
        """Check if 2Q gate on (u, v) is legal (respecting directed_2q)."""
        return (u, v) in set(self.get_coupling_edges())

    def is_reverse_edge_legal(self, u: int, v: int) -> bool:
        """Check if reverse arc (v, u) is legal when (u, v) is not."""
        edges = set(self.get_coupling_edges())
        return (u, v) not in edges and (v, u) in edges

    def edge_error_2q(self, u: int, v: int) -> float:
        """Return calibrated 2Q gate error rate on edge (u, v)."""
        if (u, v) in self.calibration.per_edge_2q:
            return self.calibration.per_edge_2q[(u, v)]
        if not self.directed_2q and (v, u) in self.calibration.per_edge_2q:
            return self.calibration.per_edge_2q[(v, u)]
        # Slight deterministic spatial variation around median for realistic calibration tie-breaking
        base = self.calibration.error_2q_median
        variation = 1.0 + 0.08 * math.sin(0.73 * u + 1.17 * v + 0.3)
        return max(1e-6, min(0.25, base * variation))

    def qubit_readout_error(self, q: int) -> float:
        """Return calibrated readout error rate on physical qubit q."""
        return self.calibration.readout_per_qubit.get(q, self.calibration.error_readout_median)

    def qubit_1q_error(self, q: int) -> float:
        """Return calibrated 1Q gate error rate on physical qubit q."""
        return self.calibration.error_1q_per_qubit.get(q, self.calibration.error_1q_median)

    def qubit_t2_us(self, q: int) -> float:
        """Return calibrated T2 dephasing time (us) on physical qubit q."""
        return self.calibration.t2_per_qubit.get(q, self.calibration.t2_median_us)

    def qubit_coords_um(self, q: int) -> tuple[float, float]:
        """Return 2D physical coordinates (x, y) in micrometers (or grid units)."""
        spacing = self.modality_physics.atom_spacing_um or 4.5
        cols = (
            9
            if self.topology == "grid_108"
            else max(1, int(math.ceil(math.sqrt(self.qubits))))
        )
        row = q // cols
        col = q % cols
        if self.topology.startswith("kagome") or self.topology.startswith("triangular"):
            x = (col + 0.5 * (row % 2)) * spacing
            y = row * (math.sqrt(3) / 2.0) * spacing
            return (x, y)
        return (col * spacing, row * spacing)

    def grid_row_col(self, q: int) -> tuple[int, int]:
        """Return (row, col) grid coordinates for Cirq GridQubit targets."""
        cols = (
            9
            if self.topology == "grid_108"
            else max(1, int(math.ceil(math.sqrt(self.qubits))))
        )
        return (q // cols, q % cols)


@lru_cache(maxsize=64)
def load_topology_edges(
    topology_name: str, num_qubits: int, directed: bool = False
) -> list[tuple[int, int]]:
    """Load or deterministically construct topology edge list for `topology_name`."""
    if topology_name == "all_to_all":
        edges: list[tuple[int, int]] = []
        for u in range(num_qubits):
            for v in range(u + 1, num_qubits):
                edges.append((u, v))
                if not directed:
                    edges.append((v, u))
        return edges

    topo_file = TOPOLOGIES_DIR / f"{topology_name}.yaml"
    if topo_file.exists():
        data = yaml.safe_load(topo_file.read_text(encoding="utf-8"))
        raw_edges = data.get("edges", [])
        edges = []
        for pair in raw_edges:
            u, v = int(pair[0]), int(pair[1])
            if u < num_qubits and v < num_qubits:
                edges.append((u, v))
                if not directed and not data.get("directed", False):
                    edges.append((v, u))
        if edges:
            return edges

    # Algorithmic builders for standard topological families
    return _build_parametric_topology(topology_name, num_qubits, directed)


def _build_parametric_topology(
    topology_name: str, num_qubits: int, directed: bool = False
) -> list[tuple[int, int]]:
    """Construct exact coupling edges for standard hardware topology families."""
    edges: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()

    def add_edge(u: int, v: int) -> None:
        if 0 <= u < num_qubits and 0 <= v < num_qubits and u != v:
            if (u, v) not in seen:
                seen.add((u, v))
                edges.append((u, v))
            if not directed and (v, u) not in seen:
                seen.add((v, u))
                edges.append((v, u))

    if topology_name.startswith("linear") or topology_name.startswith("ring"):
        for i in range(num_qubits - 1):
            add_edge(i, i + 1)
        if topology_name.startswith("ring") and num_qubits > 2:
            add_edge(num_qubits - 1, 0)
        return edges

    if topology_name.startswith("star"):
        for i in range(1, num_qubits):
            add_edge(0, i)
        return edges

    if topology_name.startswith("kagome") or topology_name.startswith("oqc"):
        # Corner-sharing triangles (Kagome lattice used by OQC Toshiko / Lucy)
        # Ensure every triangle (3*k, 3*k+1, 3*k+2) is a directed 3-cycle and bridged
        for k in range(0, num_qubits - 2, 2):
            add_edge(k, k + 1)
            add_edge(k + 1, k + 2)
            add_edge(k + 2, k)
        # Connect remaining qubits in ring/chain
        for i in range(num_qubits - 1):
            if (i, i + 1) not in seen and (i + 1, i) not in seen:
                add_edge(i, i + 1)
        if num_qubits > 2:
            add_edge(num_qubits - 1, 0)
        return edges

    if topology_name.startswith("heavy_hex"):
        # Heavy-Hex lattice: rows connected horizontally with bridge qubits every 2 columns
        cols = max(4, int(math.ceil(math.sqrt(num_qubits * 1.25))))
        for q in range(num_qubits):
            r, c = divmod(q, cols)
            # Horizontal chain along main rows
            if c + 1 < cols and q + 1 < num_qubits:
                add_edge(q, q + 1)
            # Vertical heavy-hex bridge connections on alternating columns
            if (r + c) % 2 == 0 and q + cols < num_qubits:
                add_edge(q, q + cols)
        return edges

    if topology_name.startswith("chimera") or topology_name.startswith("pegasus") or topology_name.startswith("zephyr"):
        # High-connectivity annealer graphs (K_{4,4} cells + inter-cell couplers)
        cell_size = 8
        for q in range(num_qubits):
            cell_base = (q // cell_size) * cell_size
            offset = q % cell_size
            if offset < 4:
                for right in range(4, 8):
                    add_edge(q, cell_base + right)
            if q + cell_size < num_qubits:
                add_edge(q, q + cell_size)
            if q + 1 < num_qubits:
                add_edge(q, q + 1)
        return edges

    if topology_name == "crystal_20":
        garnet_edges = [
            (0, 1), (0, 3), (1, 4), (2, 3), (2, 7), (3, 4), (3, 8), (4, 5),
            (4, 9), (5, 6), (5, 10), (6, 11), (7, 8), (7, 12), (8, 9), (8, 13),
            (9, 10), (9, 14), (10, 11), (10, 15), (11, 16), (12, 13), (13, 14),
            (13, 17), (14, 15), (14, 18), (15, 16), (15, 19), (17, 18), (18, 19),
        ]
        for u, v in garnet_edges:
            add_edge(u, v)
        return edges

    # Default: 2D square/rectangular grid (Crystal, Sycamore, Willow, Ankaa, Cepheus, Neutral Atom 2D)
    cols = (
        9
        if topology_name == "grid_108"
        else max(2, int(math.ceil(math.sqrt(num_qubits))))
    )
    for q in range(num_qubits):
        r, c = divmod(q, cols)
        if c + 1 < cols and q + 1 < num_qubits:
            add_edge(q, q + 1)
        if q + cols < num_qubits:
            add_edge(q, q + cols)
        # Diagonal couplers for Google Willow / Sycamore / Neutral Atom triangular grids
        if any(
            topology_name.startswith(p)
            for p in ("triangular", "neutral_atom", "hex", "crystal_54")
        ):
            if c + 1 < cols and q + cols + 1 < num_qubits:
                add_edge(q, q + cols + 1)
    return edges


CHIP_ALIASES: dict[str, str] = {
    # Quantinuum syntax checker / emulator aliases
    "quantinuum_h2_1sc": "quantinuum_h2_1",
    "quantinuum_h2_1e": "quantinuum_h2_1",
    "quantinuum_h2_2sc": "quantinuum_h2_2",
    "quantinuum_h2_2e": "quantinuum_h2_2",
    "quantinuum_h1_1sc": "quantinuum_h1_1",
    "quantinuum_h1_1e": "quantinuum_h1_1",
    "quantinuum_helios_1sc": "quantinuum_helios_1",
    "quantinuum_helios_1e": "quantinuum_helios_1",
    "h2-1": "quantinuum_h2_1",
    "h2-1sc": "quantinuum_h2_1",
    "h2-1e": "quantinuum_h2_1",
    "h1-1": "quantinuum_h1_1",
    "h1-1sc": "quantinuum_h1_1",
    "h1-1e": "quantinuum_h1_1",
    # Common IBM family and processor aliases
    "ibm_heron_r2": "ibm_fez",
    "ibm_heron_r3": "ibm_kingston",
    "ibm_brisbane": "ibm_fez",
    "ibm_sherbrooke": "ibm_kingston",
    "ibm_torino": "ibm_fez",
    "ibm_kyiv": "ibm_marrakesh",
    # Cross-modality processor aliases
    "pasqal_fresnel_100q": "pasqal_fresnel",
    "intel_tunnel_falls_12q": "intel_tunnel_falls",
    "alice_bob_boson_4": "alicebob_boson_4",
    "dwave_advantage_4_1": "dwave_advantage_system4_1",
    "rigetti_cepheus_1_108q": "rigetti_cepheus_1",
    "sv1": "iqm_garnet",
    "dm1": "iqm_garnet",
    "tn1": "iqm_garnet",
}


def normalize_chip_name(name: str) -> str:
    """Normalize chip identifier to canonical registry filename."""
    clean = name.strip().lower().replace("-", "_").replace(".", "_")
    return CHIP_ALIASES.get(clean, clean)


def validate_chip_dict(data: dict[str, Any]) -> list[str]:
    """Validate a raw dictionary against schema_version: 2."""
    errors: list[str] = []
    if data.get("schema_version") != 2:
        errors.append(f"Expected schema_version: 2, got {data.get('schema_version')!r}")
    required = [
        "name",
        "vendor",
        "family",
        "modality",
        "status",
        "as_of",
        "source",
        "qubits",
        "topology",
        "directed_2q",
        "missing_qubits",
        "missing_edges",
        "contiguous_qubits",
        "index_base",
        "native_gates",
        "entangler",
        "secondary_entanglers",
        "basis",
        "virtual_z",
        "angle_unit",
        "reset",
        "mid_circuit_measure",
        "feedforward",
        "terminal_measure_only",
        "calibration",
        "modality_physics",
        "submit",
    ]
    for req in required:
        if req not in data:
            errors.append(f"Missing required field '{req}'")
    return errors


def _parse_chip_dict(data: dict[str, Any], requested_name: str | None = None) -> ChipRecord:
    errors = validate_chip_dict(data)
    if errors:
        raise ValueError(f"Invalid chip record {data.get('name')}: {'; '.join(errors)}")

    cal_raw = data["calibration"]
    t1_raw = cal_raw.get("t1_us", {})
    t2_raw = cal_raw.get("t2_us", {})
    err_raw = cal_raw.get("gate_errors", {})
    per_edge: dict[tuple[int, int], float] = {}
    for k, v in (err_raw.get("per_edge_2q") or {}).items():
        if isinstance(k, str) and "-" in k:
            parts = k.split("-")
            per_edge[(int(parts[0]), int(parts[1]))] = float(v)
        elif isinstance(k, (list, tuple)) and len(k) == 2:
            per_edge[(int(k[0]), int(k[1]))] = float(v)

    cal = CalibrationData(
        t1_median_us=float(t1_raw.get("median", 150.0)),
        t1_per_qubit={int(k): float(v) for k, v in (t1_raw.get("per_qubit") or {}).items()},
        t2_median_us=float(t2_raw.get("median", 120.0)),
        t2_per_qubit={int(k): float(v) for k, v in (t2_raw.get("per_qubit") or {}).items()},
        gate_durations_ns={
            str(k): float(v) for k, v in (cal_raw.get("gate_durations_ns") or {}).items()
        },
        error_1q_median=float(err_raw.get("1q_median", 2.5e-4)),
        error_2q_median=float(err_raw.get("2q_median", 1.5e-3)),
        error_readout_median=float(err_raw.get("readout_median", 1.0e-2)),
        per_edge_2q=per_edge,
        error_1q_per_qubit={
            int(k): float(v) for k, v in (err_raw.get("per_qubit_1q") or {}).items()
        },
        readout_per_qubit={
            int(k): float(v) for k, v in (err_raw.get("per_qubit_readout") or {}).items()
        },
    )

    mp_raw = data.get("modality_physics") or {}
    mp = ModalityPhysics(
        rydberg_blockade_radius_um=(
            float(mp_raw["rydberg_blockade_radius_um"])
            if mp_raw.get("rydberg_blockade_radius_um") is not None
            else None
        ),
        atom_spacing_um=float(mp_raw.get("atom_spacing_um") or 4.5),
        interaction_zones=(
            int(mp_raw["interaction_zones"])
            if mp_raw.get("interaction_zones") is not None
            else None
        ),
        shuttle_latency_us=(
            float(mp_raw["shuttle_latency_us"])
            if mp_raw.get("shuttle_latency_us") is not None
            else None
        ),
        heralded_2q_success_prob=(
            float(mp_raw["heralded_2q_success_prob"])
            if mp_raw.get("heralded_2q_success_prob") is not None
            else None
        ),
    )

    sub_raw = data["submit"]
    pricing = sub_raw.get("pricing") or {}
    device_name = str(sub_raw["device"])
    per_task = float(pricing.get("per_task_usd", 0.0))
    per_shot = float(pricing.get("per_shot_usd", 0.0))
    per_min = float(pricing.get("per_minute_usd", 0.0))

    # Handle Quantinuum *sc / *e zero-cost syntax checker and emulator aliases
    if requested_name:
        req_clean = requested_name.strip().lower().replace("-", "_")
        if req_clean.endswith("sc") or req_clean.endswith("_e") or req_clean in (
            "quantinuum_h2_1e",
            "quantinuum_h2_2e",
            "quantinuum_h1_1e",
            "quantinuum_helios_1e",
        ):
            per_task = 0.0
            per_shot = 0.0
            per_min = 0.0
            if req_clean.endswith("sc"):
                device_name = device_name + "sc"
            elif req_clean.endswith("e"):
                device_name = device_name + "e"

    submit = SubmitConfig(
        provider=str(sub_raw["provider"]),
        adapter=str(sub_raw["adapter"]),
        dialect=str(sub_raw["dialect"]),
        device=device_name,
        max_shots=int(sub_raw.get("max_shots", 100000)),
        max_gates=int(sub_raw.get("max_gates", 50000)),
        per_task_usd=per_task,
        per_shot_usd=per_shot,
        per_minute_usd=per_min,
        options=dict(sub_raw.get("options") or {}),
    )

    ar_raw = data.get("angle_range")
    angle_range: tuple[float, float] | None = None
    if isinstance(ar_raw, (list, tuple)) and len(ar_raw) == 2:
        angle_range = (float(ar_raw[0]), float(ar_raw[1]))

    missing_edges = tuple(
        (int(pair[0]), int(pair[1])) for pair in (data.get("missing_edges") or [])
    )

    return ChipRecord(
        schema_version=int(data["schema_version"]),
        name=str(data["name"]),
        vendor=str(data["vendor"]),
        family=str(data["family"]),
        modality=str(data["modality"]),
        status=str(data["status"]),
        as_of=str(data["as_of"]),
        source=str(data["source"]),
        qubits=int(data["qubits"]),
        topology=str(data["topology"]),
        directed_2q=bool(data["directed_2q"]),
        missing_qubits=tuple(int(q) for q in (data.get("missing_qubits") or [])),
        missing_edges=missing_edges,
        contiguous_qubits=bool(data["contiguous_qubits"]),
        index_base=int(data["index_base"]),
        native_gates=tuple(str(g) for g in data["native_gates"]),
        entangler=str(data["entangler"]),
        secondary_entanglers=tuple(str(g) for g in (data.get("secondary_entanglers") or [])),
        basis=str(data["basis"]),
        virtual_z=str(data["virtual_z"]),
        angle_unit=str(data["angle_unit"]),
        angle_range=angle_range,
        reset=bool(data["reset"]),
        mid_circuit_measure=bool(data["mid_circuit_measure"]),
        feedforward=str(data["feedforward"]),
        terminal_measure_only=bool(data["terminal_measure_only"]),
        calibration=cal,
        modality_physics=mp,
        submit=submit,
        topology_verified=bool(data.get("topology_verified", True)),
        raw_data=data,
    )


@lru_cache(maxsize=128)
def load_chip(name: str) -> ChipRecord:
    """Load and validate a ChipRecord by name or alias."""
    canonical = normalize_chip_name(name)
    chip_path = CHIPS_DIR / f"{canonical}.yaml"
    if not chip_path.exists():
        available = sorted(p.stem for p in CHIPS_DIR.glob("*.yaml"))
        raise KeyError(
            f"Unknown target chip '{name}' (normalized: '{canonical}'). "
            f"Available chips ({len(available)}): {', '.join(available[:12])}..."
        )
    data = yaml.safe_load(chip_path.read_text(encoding="utf-8"))
    return _parse_chip_dict(data, requested_name=name)


def list_chips(
    vendor: str | None = None,
    modality: str | None = None,
    status: str | None = None,
) -> list[ChipRecord]:
    """Return all registered ChipRecords filtered by optional criteria."""
    records: list[ChipRecord] = []
    for path in sorted(CHIPS_DIR.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        rec = _parse_chip_dict(data)
        if vendor and rec.vendor.lower() != vendor.lower():
            continue
        if modality and rec.modality.lower() != modality.lower():
            continue
        if status and rec.status.lower() != status.lower():
            continue
        records.append(rec)
    return records


def list_chip_ids() -> list[str]:
    """Return sorted canonical chip identifiers."""
    return [p.stem for p in sorted(CHIPS_DIR.glob("*.yaml"))]


load_chip_profile = load_chip
ChipProfile = ChipRecord

