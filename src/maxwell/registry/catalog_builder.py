"""Generator for all 60 canonical Maxwell schema_version: 2 QPU chip profiles and topologies."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from maxwell.registry.loader import CHIPS_DIR, TOPOLOGIES_DIR, _build_parametric_topology


def _base_record(
    *,
    name: str,
    vendor: str,
    family: str,
    modality: str,
    status: str,
    source: str,
    qubits: int,
    topology: str,
    directed_2q: bool = False,
    missing_qubits: list[int] | None = None,
    missing_edges: list[list[int]] | None = None,
    contiguous_qubits: bool = False,
    index_base: int = 0,
    native_gates: list[str],
    entangler: str,
    secondary_entanglers: list[str] | None = None,
    basis: str,
    virtual_z: str,
    angle_unit: str = "radians",
    angle_range: list[float] | None = None,
    reset: bool = True,
    mid_circuit_measure: bool = True,
    feedforward: str = "none",
    terminal_measure_only: bool = False,
    t1_us: float = 180.0,
    t2_us: float = 140.0,
    dur_1q_ns: float = 32.0,
    dur_rz_ns: float = 0.0,
    dur_2q_ns: float = 68.0,
    dur_meas_ns: float = 1000.0,
    dur_reset_ns: float = 1200.0,
    err_1q: float = 2.2e-4,
    err_2q: float = 1.6e-3,
    err_ro: float = 1.1e-2,
    rydberg_blockade_radius_um: float | None = None,
    atom_spacing_um: float = 4.5,
    interaction_zones: int | None = None,
    shuttle_latency_us: float | None = None,
    heralded_2q_success_prob: float | None = None,
    provider: str,
    adapter: str,
    dialect: str,
    device: str,
    max_shots: int = 100000,
    max_gates: int = 50000,
    per_task_usd: float = 0.0,
    per_shot_usd: float = 0.0,
    per_minute_usd: float = 0.0,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "name": name,
        "vendor": vendor,
        "family": family,
        "modality": modality,
        "status": status,
        "as_of": "2026-10-18",
        "source": source,
        "qubits": qubits,
        "topology": topology,
        "directed_2q": directed_2q,
        "missing_qubits": missing_qubits or [],
        "missing_edges": missing_edges or [],
        "contiguous_qubits": contiguous_qubits,
        "index_base": index_base,
        "native_gates": native_gates,
        "entangler": entangler,
        "secondary_entanglers": secondary_entanglers or [],
        "basis": basis,
        "virtual_z": virtual_z,
        "angle_unit": angle_unit,
        "angle_range": angle_range,
        "reset": reset,
        "mid_circuit_measure": mid_circuit_measure,
        "feedforward": feedforward,
        "terminal_measure_only": terminal_measure_only,
        "calibration": {
            "t1_us": {"median": t1_us, "per_qubit": {}},
            "t2_us": {"median": t2_us, "per_qubit": {}},
            "gate_durations_ns": {
                "1q": dur_1q_ns,
                "rz": dur_rz_ns,
                "2q": dur_2q_ns,
                "measure": dur_meas_ns,
                "reset": dur_reset_ns,
            },
            "gate_errors": {
                "1q_median": err_1q,
                "2q_median": err_2q,
                "readout_median": err_ro,
                "per_edge_2q": {},
            },
        },
        "modality_physics": {
            "rydberg_blockade_radius_um": rydberg_blockade_radius_um,
            "atom_spacing_um": atom_spacing_um,
            "interaction_zones": interaction_zones,
            "shuttle_latency_us": shuttle_latency_us,
            "heralded_2q_success_prob": heralded_2q_success_prob,
        },
        "submit": {
            "provider": provider,
            "adapter": adapter,
            "dialect": dialect,
            "device": device,
            "max_shots": max_shots,
            "max_gates": max_gates,
            "pricing": {
                "per_task_usd": per_task_usd,
                "per_shot_usd": per_shot_usd,
                "per_minute_usd": per_minute_usd,
            },
            "options": options or {},
        },
    }


def build_all_60_chips() -> list[dict[str, Any]]:
    """Return all 60 QPU chip profiles across the 15 vendor/modality families."""
    chips: list[dict[str, Any]] = []

    # 1. IBM Quantum (12 chips)
    ibm_specs = [
        ("ibm_fez", "Heron r2", 156, "heavy_hex_156", 260.0, 190.0, 1.4e-3),
        ("ibm_kingston", "Heron r2", 156, "heavy_hex_156", 255.0, 185.0, 1.45e-3),
        ("ibm_marrakesh", "Heron r2", 156, "heavy_hex_156", 250.0, 180.0, 1.5e-3),
        ("ibm_heron_r2", "Heron r2", 156, "heavy_hex_156", 260.0, 190.0, 1.4e-3),
        ("ibm_aachen", "Heron r3", 156, "heavy_hex_156", 290.0, 210.0, 1.1e-3),
        ("ibm_boston", "Heron r3", 156, "heavy_hex_156", 295.0, 215.0, 1.05e-3),
        ("ibm_pittsburgh", "Heron r3", 156, "heavy_hex_156", 285.0, 205.0, 1.15e-3),
        ("ibm_heron_r3", "Heron r3", 156, "heavy_hex_156", 290.0, 210.0, 1.1e-3),
        ("ibm_berlin", "Nighthawk r1", 120, "heavy_hex_120", 310.0, 230.0, 9.5e-4),
        ("ibm_miami", "Nighthawk r1", 120, "heavy_hex_120", 305.0, 225.0, 9.8e-4),
        ("ibm_phoenix", "Nighthawk r1", 120, "heavy_hex_120", 315.0, 235.0, 9.2e-4),
        ("ibm_nighthawk_r1", "Nighthawk r1", 120, "heavy_hex_120", 310.0, 230.0, 9.5e-4),
    ]
    for name, fam, nq, topo, t1, t2, e2q in ibm_specs:
        chips.append(
            _base_record(
                name=name,
                vendor="ibm",
                family=fam,
                modality="superconducting" if name == "ibm_aachen" else "superconducting_transmon",
                status="live",
                source="https://quantum.cloud.ibm.com/docs/en/guides/processor-types",
                qubits=nq,
                topology=topo,
                native_gates=["cz", "id", "rx", "rz", "rzz", "sx", "x"],
                entangler="cz",
                secondary_entanglers=["rzz"],
                basis="zsx",
                virtual_z="explicit",
                reset=True,
                mid_circuit_measure=True,
                feedforward="limited",
                terminal_measure_only=False,
                t1_us=t1,
                t2_us=t2,
                dur_1q_ns=32.0,
                dur_2q_ns=68.0,
                dur_meas_ns=1240.0,
                err_1q=2.1e-4,
                err_2q=e2q,
                err_ro=1.1e-2,
                provider="ibm",
                adapter="ibm",
                dialect="qasm3-ibm",
                device=name,
                per_minute_usd=0.0,
                options={"use_fractional_gates": "auto"},
            )
        )

    # 2. Google Quantum AI (5 chips)
    google_specs = [
        ("google_sycamore", "Sycamore", 54, "sycamore_53", [3], "syc", ["sqrt_iswap", "cz"], 28.0, 18.0, 3.5e-3),
        ("google_weber", "Sycamore", 53, "sycamore_53", [], "syc", ["sqrt_iswap", "cz"], 26.0, 17.0, 3.8e-3),
        ("google_rainbow", "Sycamore", 23, "sycamore_23", [], "syc", ["sqrt_iswap", "cz"], 27.0, 18.0, 3.6e-3),
        ("google_willow", "Willow", 105, "willow_105", [], "cz", ["syc", "sqrt_iswap"], 98.0, 89.0, 1.4e-3),
        ("google_willow_pink", "Willow", 105, "willow_105", [], "cz", ["syc", "sqrt_iswap"], 95.0, 85.0, 1.5e-3),
    ]
    for name, fam, nq, topo, mq, ent, sec, t1, t2, e2q in google_specs:
        chips.append(
            _base_record(
                name=name,
                vendor="google",
                family=fam,
                modality="superconducting_transmon",
                status="live",
                source="https://quantumai.google/hardware",
                qubits=nq,
                topology=topo,
                missing_qubits=mq,
                native_gates=["phased_xz", "rz", "syc", "sqrt_iswap", "cz"],
                entangler=ent,
                secondary_entanglers=sec,
                basis="phased_xz",
                virtual_z="absorbed",
                reset=True,
                mid_circuit_measure=True,
                feedforward="limited",
                t1_us=t1,
                t2_us=t2,
                dur_1q_ns=25.0,
                dur_2q_ns=12.0 if ent == "syc" else 24.0,
                err_1q=6.0e-4,
                err_2q=e2q,
                err_ro=8.0e-3,
                provider="google",
                adapter="google",
                dialect="cirq-json",
                device=name,
            )
        )

    # 3. Rigetti (3 chips)
    rigetti_specs = [
        ("rigetti_ankaa_3", "Ankaa", 84, "grid_84", [], ["rx", "rz", "iswap", "cz"], "iswap", ["cz"], "arn:aws:braket:us-west-1::device/qpu/rigetti/Ankaa-3", 0.30, 0.00090),
        ("rigetti_cepheus_1", "Cepheus", 108, "grid_108", [8], ["rx", "rz", "cz"], "cz", [], "arn:aws:braket:us-west-1::device/qpu/rigetti/Cepheus-1-108Q", 0.30, 0.00090),
        ("rigetti_novera_qpu", "Novera", 9, "grid_9", [], ["rx", "rz", "iswap", "cz"], "iswap", ["cz"], "rigetti_novera_9q", 0.0, 0.0),
    ]
    for name, fam, nq, topo, mq, ngates, ent, sec_ent, dev, ptask, pshot in rigetti_specs:
        chips.append(
            _base_record(
                name=name,
                vendor="rigetti",
                family=fam,
                modality="superconducting_transmon",
                status="live",
                source="https://qcs.rigetti.com",
                qubits=nq,
                topology=topo,
                missing_qubits=mq,
                native_gates=ngates,
                entangler=ent,
                secondary_entanglers=sec_ent,
                basis="rx_pi2_rz",
                virtual_z="explicit",
                reset=False,
                mid_circuit_measure=False,
                feedforward="none",
                terminal_measure_only=True,
                t1_us=32.0,
                t2_us=24.0,
                dur_1q_ns=40.0,
                dur_2q_ns=72.0,
                err_1q=1.2e-3,
                err_2q=6.5e-3,
                err_ro=2.2e-2,
                provider="aws_braket",
                adapter="braket",
                dialect="qasm3-braket",
                device=dev,
                per_task_usd=ptask,
                per_shot_usd=pshot,
            )
        )

    # 4. IQM (4 chips)
    iqm_specs = [
        ("iqm_garnet", "Crystal 20", 20, "crystal_20", "none", True, "arn:aws:braket:eu-north-1::device/qpu/iqm/Garnet"),
        ("iqm_emerald", "Crystal 54", 54, "crystal_54", "none", True, "arn:aws:braket:eu-north-1::device/qpu/iqm/Emerald"),
        ("iqm_sirius", "Star 16", 16, "star_16", "none", True, "iqm_sirius"),
        ("iqm_deneb", "Star 6", 6, "star_6", "limited", False, "iqm_deneb"),
    ]
    for name, fam, nq, topo, ff, term_only, dev in iqm_specs:
        chips.append(
            _base_record(
                name=name,
                vendor="iqm",
                family=fam,
                modality="superconducting_transmon",
                status="live",
                source="https://www.meetiqm.com/products",
                qubits=nq,
                topology=topo,
                index_base=1,
                native_gates=["prx", "cz"],
                entangler="cz",
                basis="prx",
                virtual_z="absorbed",
                reset=not term_only,
                mid_circuit_measure=not term_only,
                feedforward=ff,
                terminal_measure_only=term_only,
                t1_us=45.0,
                t2_us=36.0,
                dur_1q_ns=20.0,
                dur_2q_ns=40.0,
                err_1q=4.5e-4,
                err_2q=2.8e-3,
                err_ro=1.5e-2,
                provider="aws_braket",
                adapter="braket",
                dialect="qasm3-braket",
                device=dev,
                per_task_usd=0.30,
                per_shot_usd=0.00145,
            )
        )

    # 5. OQC (2 chips)
    oqc_specs = [
        ("oqc_toshiko", "Toshiko", 32, "kagome_32", "live", "arn:aws:braket:eu-west-2::device/qpu/oqc/Toshiko"),
        ("oqc_lucy", "Lucy", 8, "ring_8", "deprecated", "arn:aws:braket:eu-west-2::device/qpu/oqc/Lucy"),
    ]
    for name, fam, nq, topo, status, dev in oqc_specs:
        chips.append(
            _base_record(
                name=name,
                vendor="oqc",
                family=fam,
                modality="superconducting_coaxmon",
                status=status,
                source="https://oqc.tech/hardware",
                qubits=nq,
                topology=topo,
                directed_2q=True,
                native_gates=["rz", "sx", "x", "ecr"],
                entangler="ecr",
                basis="zsx",
                virtual_z="explicit",
                reset=False,
                mid_circuit_measure=False,
                feedforward="none",
                terminal_measure_only=True,
                t1_us=55.0,
                t2_us=42.0,
                dur_1q_ns=30.0,
                dur_2q_ns=80.0,
                err_1q=5.5e-4,
                err_2q=5.2e-3,
                err_ro=1.8e-2,
                provider="aws_braket",
                adapter="braket",
                dialect="qasm3-braket",
                device=dev,
                per_task_usd=0.30,
                per_shot_usd=0.00090,
            )
        )

    # 6. Alice & Bob (3 chips)
    ab_specs = [
        ("alicebob_boson_4", "Boson", 16, "linear_16", "live"),
        ("alicebob_emu_6q_physical", "Felis Cat", 6, "linear_6", "live"),
        ("alicebob_graphene", "Graphene Cat", 100, "heavy_hex_100", "roadmap"),
    ]
    for name, fam, nq, topo, status in ab_specs:
        chips.append(
            _base_record(
                name=name,
                vendor="alicebob",
                family=fam,
                modality="superconducting_cat",
                status=status,
                source="https://alice-bob.com/roadmap",
                qubits=nq,
                topology=topo,
                native_gates=["rx", "rz", "h", "x", "z", "cx"],
                entangler="cx",
                basis="zsx",
                virtual_z="explicit",
                reset=True,
                mid_circuit_measure=True,
                feedforward="limited",
                t1_us=10000.0,  # Cat-qubit bit-flip protection
                t2_us=45.0,
                dur_1q_ns=100.0,
                dur_2q_ns=250.0,
                err_1q=8.0e-4,
                err_2q=3.5e-3,
                err_ro=1.0e-2,
                provider="alicebob",
                adapter="alicebob",
                dialect="qasm2",
                device=name,
            )
        )

    # 7. IonQ (5 chips)
    ionq_specs = [
        ("ionq_forte_1", "Forte", 36, "live", "arn:aws:braket:us-east-1::device/qpu/ionq/Forte-1", 1.8e-3),
        ("ionq_forte_enterprise_1", "Forte Enterprise", 36, "live", "arn:aws:braket:us-east-1::device/qpu/ionq/Forte-Enterprise-1", 1.5e-3),
        ("ionq_aria_1", "Aria", 25, "live", "arn:aws:braket:us-east-1::device/qpu/ionq/Aria-1", 2.5e-3),
        ("ionq_aria_2", "Aria", 25, "live", "arn:aws:braket:us-east-1::device/qpu/ionq/Aria-2", 2.4e-3),
        ("ionq_tempo", "Tempo", 64, "roadmap", "ionq.qpu.tempo", 1.0e-3),
    ]
    for name, fam, nq, status, dev, e2q in ionq_specs:
        is_aria = fam == "Aria"
        chips.append(
            _base_record(
                name=name,
                vendor="ionq",
                family=fam,
                modality="trapped_ion",
                status=status,
                source="https://ionq.com/quantum-systems",
                qubits=nq,
                topology="all_to_all",
                contiguous_qubits=True,
                native_gates=["gpi", "gpi2", "ms"] if is_aria else ["gpi", "gpi2", "zz"],
                entangler="ms" if is_aria else "zz",
                secondary_entanglers=["zz"] if is_aria else ["ms"],
                basis="gpi",
                virtual_z="absorbed",
                angle_unit="radians",
                reset=False,
                mid_circuit_measure=False,
                feedforward="none",
                terminal_measure_only=True,
                t1_us=10000000.0,
                t2_us=1000000.0,
                dur_1q_ns=135000.0,
                dur_2q_ns=600000.0,
                dur_meas_ns=300000.0,
                err_1q=1.5e-4,
                err_2q=e2q,
                err_ro=4.0e-3,
                provider="aws_braket",
                adapter="braket",
                dialect="qasm3-braket",
                device=dev,
                per_task_usd=0.30,
                per_shot_usd=0.03,
            )
        )

    # 8. Quantinuum (4 chips)
    qtn_specs = [
        ("quantinuum_h2_1", "System Model H2", 56, 4, 120.0, "quantinuum.qpu.h2-1", 1.1e-3),
        ("quantinuum_h2_2", "System Model H2", 56, 4, 120.0, "quantinuum.qpu.h2-2", 1.1e-3),
        ("quantinuum_h1_1", "System Model H1", 20, 5, 100.0, "quantinuum.qpu.h1-1", 1.2e-3),
        ("quantinuum_helios_1", "Helios", 96, 8, 90.0, "quantinuum.qpu.helios-1", 8.0e-4),
    ]
    for name, fam, nq, zones, shuttle, dev, e2q in qtn_specs:
        chips.append(
            _base_record(
                name=name,
                vendor="quantinuum",
                family=fam,
                modality="trapped_ion",
                status="live",
                source="https://www.quantinuum.com/hardware",
                qubits=nq,
                topology="all_to_all",
                native_gates=["u1q", "rz", "zz", "rzz"],
                entangler="zz",
                secondary_entanglers=["rzz"],
                basis="u1q_rz",
                virtual_z="explicit",
                reset=True,
                mid_circuit_measure=True,
                feedforward="full",
                terminal_measure_only=False,
                t1_us=60000000.0,
                t2_us=4000000.0,
                dur_1q_ns=25000.0,
                dur_2q_ns=250000.0,
                dur_meas_ns=150000.0,
                err_1q=2.5e-5,
                err_2q=e2q,
                err_ro=1.2e-3,
                interaction_zones=zones,
                shuttle_latency_us=shuttle,
                provider="azure_quantum",
                adapter="azure",
                dialect="qir-adaptive",
                device=dev,
                per_task_usd=0.0,
                per_shot_usd=0.0,
            )
        )

    # 9. AQT (3 chips)
    aqt_specs = [
        ("aqt_ibex_q1", "Ibex Q1", 12, "live"),
        ("aqt_pine", "Pine", 24, "live"),
        ("aqt_marmot", "Marmot", 20, "offline_only"),
    ]
    for name, fam, nq, status in aqt_specs:
        chips.append(
            _base_record(
                name=name,
                vendor="aqt",
                family=fam,
                modality="trapped_ion",
                status=status,
                source="https://www.aqt.eu/products/ibex-q1/",
                qubits=nq,
                topology="all_to_all",
                native_gates=["r", "rz", "rxx"],
                entangler="rxx",
                basis="prx",
                virtual_z="explicit",
                angle_unit="pi_units",
                reset=False,
                mid_circuit_measure=False,
                feedforward="none",
                terminal_measure_only=True,
                t1_us=15000000.0,
                t2_us=800000.0,
                dur_1q_ns=15000.0,
                dur_2q_ns=200000.0,
                err_1q=3.0e-4,
                err_2q=3.2e-3,
                err_ro=4.5e-3,
                provider="aqt",
                adapter="aqt",
                dialect="aqt-json",
                device=name,
                max_shots=2000,
            )
        )

    # 10. Neutral Atom (6 chips: QuEra, Pasqal, Atom Computing)
    na_specs = [
        ("quera_gemini", "quera", "Gemini Gate", 64, "neutral_atom_64", "live", "full", 8.5, "aws_braket", "braket", "qasm3-braket"),
        ("quera_aquila", "quera", "Aquila Analog", 256, "neutral_atom_256", "live", "none", 8.8, "aws_braket", "braket", "ahs-json"),
        ("pasqal_fresnel", "pasqal", "Fresnel", 100, "triangular_100", "live", "none", 9.0, "azure_quantum", "azure", "qir-base"),
        ("pasqal_orion", "pasqal", "Orion", 100, "triangular_100", "live", "none", 9.0, "azure_quantum", "azure", "qir-base"),
        ("atom_phoenix", "atom_computing", "Phoenix", 100, "neutral_atom_100", "live", "full", 8.0, "azure_quantum", "azure", "qir-adaptive"),
        ("atom_rose", "atom_computing", "Rose", 1180, "neutral_atom_1180", "roadmap", "full", 8.0, "azure_quantum", "azure", "qir-adaptive"),
    ]
    for name, vendor, fam, nq, topo, status, ff, rb_um, prov, adap, dial in na_specs:
        chips.append(
            _base_record(
                name=name,
                vendor=vendor,
                family=fam,
                modality="neutral_atom",
                status=status,
                source=f"https://docs.{vendor}.com",
                qubits=nq,
                topology=topo,
                native_gates=["prx", "rz", "cz"],
                entangler="cz",
                basis="prx",
                virtual_z="absorbed",
                reset=(ff == "full"),
                mid_circuit_measure=(ff == "full"),
                feedforward=ff,
                terminal_measure_only=(ff == "none"),
                t1_us=4000000.0,
                t2_us=1500000.0,
                dur_1q_ns=1000.0,
                dur_2q_ns=500.0,
                err_1q=6.0e-4,
                err_2q=4.5e-3,
                err_ro=1.2e-2,
                rydberg_blockade_radius_um=rb_um,
                atom_spacing_um=4.5,
                provider=prov,
                adapter=adap,
                dialect=dial,
                device=name,
            )
        )

    # 11. Photonic (4 chips: Quandela, Xanadu)
    photonic_specs = [
        ("quandela_ascella", "quandela", "Ascella", 12, "linear_12", 0.1111, "qasm2"),
        ("quandela_belenos", "quandela", "Belenos", 24, "linear_24", 0.1111, "qasm2"),
        ("xanadu_borealis", "xanadu", "Borealis", 216, "ring_216", None, "blackbird"),
        ("xanadu_x8", "xanadu", "X-Series", 8, "ring_8", None, "blackbird"),
    ]
    for name, vendor, fam, nq, topo, hprob, dial in photonic_specs:
        chips.append(
            _base_record(
                name=name,
                vendor=vendor,
                family=fam,
                modality="photonic",
                status="live",
                source=f"https://{vendor}.ai",
                qubits=nq,
                topology=topo,
                native_gates=["rx", "rz", "cz"],
                entangler="cz",
                basis="zsx",
                virtual_z="explicit",
                reset=False,
                mid_circuit_measure=False,
                feedforward="none",
                terminal_measure_only=True,
                t1_us=1000.0,
                t2_us=1000.0,
                dur_1q_ns=10.0,
                dur_2q_ns=25.0,
                err_1q=8.0e-4,
                err_2q=8.5e-3,
                err_ro=2.0e-2,
                heralded_2q_success_prob=hprob,
                provider=vendor,
                adapter="local",
                dialect=dial,
                device=name,
            )
        )

    # 12. Silicon Spin (4 chips: Intel, QuTech, Diraq)
    spin_specs = [
        ("intel_tunnel_falls", "intel", "Tunnel Falls", 12, "linear_12", "offline_only", "sqrt_swap", ["cz"]),
        ("qutech_spin_4", "qutech", "Spin-4", 4, "linear_4", "live", "cz", ["sqrt_swap"]),
        ("qutech_starmon_7", "qutech", "Starmon-7", 7, "grid_7", "live", "cz", []),
        ("diraq_sige_6", "diraq", "SiGe-6", 6, "linear_6", "offline_only", "sqrt_swap", ["cz"]),
    ]
    for name, vendor, fam, nq, topo, status, ent, sec in spin_specs:
        chips.append(
            _base_record(
                name=name,
                vendor=vendor,
                family=fam,
                modality="silicon_spin",
                status=status,
                source=f"https://{vendor}.com",
                qubits=nq,
                topology=topo,
                native_gates=["rx", "rz", "sqrt_swap", "cz"],
                entangler=ent,
                secondary_entanglers=sec,
                basis="rx_pi2_rz",
                virtual_z="explicit",
                reset=False,
                mid_circuit_measure=False,
                feedforward="none",
                terminal_measure_only=True,
                t1_us=1000.0,
                t2_us=45.0,
                dur_1q_ns=50.0,
                dur_2q_ns=40.0,
                err_1q=7.0e-4,
                err_2q=4.8e-3,
                err_ro=1.8e-2,
                provider=vendor,
                adapter="local",
                dialect="qasm3",
                device=name,
            )
        )

    # 13. Diamond NV (2 chips: Quantum Brilliance, QuTech)
    nv_specs = [
        ("qb_qdk_2", "quantum_brilliance", "QDK 2.0", 4, "star_4", "live"),
        ("qutech_nv_center_5", "qutech", "NV-5", 5, "star_5", "offline_only"),
    ]
    for name, vendor, fam, nq, topo, status in nv_specs:
        chips.append(
            _base_record(
                name=name,
                vendor=vendor,
                family=fam,
                modality="diamond_nv",
                status=status,
                source="https://quantumbrilliance.com",
                qubits=nq,
                topology=topo,
                native_gates=["rx", "rz", "cz"],
                entangler="cz",
                basis="prx",
                virtual_z="absorbed",
                reset=True,
                mid_circuit_measure=False,
                feedforward="none",
                terminal_measure_only=True,
                t1_us=10000.0,
                t2_us=1500.0,
                dur_1q_ns=80.0,
                dur_2q_ns=400.0,
                err_1q=5.0e-4,
                err_2q=6.0e-3,
                err_ro=2.5e-2,
                provider=vendor,
                adapter="local",
                dialect="qasm3",
                device=name,
            )
        )

    # 14. Topological Majorana (1 chip: Microsoft)
    chips.append(
        _base_record(
            name="microsoft_majorana_1",
            vendor="microsoft",
            family="Majorana 1 Tetron",
            modality="topological",
            status="roadmap",
            source="https://azure.microsoft.com/en-us/solutions/quantum-computing",
            qubits=8,
            topology="tetron_8",
            native_gates=["h", "s", "sdg", "x", "z", "cx"],
            entangler="cx",
            basis="discrete",
            virtual_z="none",
            reset=True,
            mid_circuit_measure=True,
            feedforward="full",
            terminal_measure_only=False,
            t1_us=100000.0,
            t2_us=100000.0,
            dur_1q_ns=100.0,
            dur_2q_ns=200.0,
            err_1q=1.0e-6,
            err_2q=1.0e-5,
            err_ro=1.0e-4,
            provider="azure_quantum",
            adapter="azure",
            dialect="qir-adaptive",
            device="microsoft.qpu.majorana-1",
        )
    )

    # 15. Quantum Annealing (2 chips: D-Wave)
    dwave_specs = [
        ("dwave_advantage_system4_1", "Advantage Pegasus", 5000, "pegasus_5000"),
        ("dwave_advantage2_prototype2_6", "Advantage2 Zephyr", 1200, "zephyr_1200"),
    ]
    for name, fam, nq, topo in dwave_specs:
        chips.append(
            _base_record(
                name=name,
                vendor="dwave",
                family=fam,
                modality="quantum_annealing",
                status="live",
                source="https://www.dwavesys.com/solutions-and-products/systems/",
                qubits=nq,
                topology=topo,
                native_gates=["rz", "rzz"],
                entangler="",
                basis="zsx",
                virtual_z="none",
                reset=False,
                mid_circuit_measure=False,
                feedforward="none",
                terminal_measure_only=True,
                provider="dwave_leap",
                adapter="local",
                dialect="bqm-json",
                device=name,
            )
        )

    return chips


def materialize_registry(
    chips_dir: Path = CHIPS_DIR, topologies_dir: Path = TOPOLOGIES_DIR
) -> int:
    """Write all 60 chip YAML files and standard topology YAML files to disk."""
    chips_dir.mkdir(parents=True, exist_ok=True)
    topologies_dir.mkdir(parents=True, exist_ok=True)

    chips = build_all_60_chips()
    for record in chips:
        out_path = chips_dir / f"{record['name']}.yaml"
        out_path.write_text(
            yaml.safe_dump(record, sort_keys=False, default_flow_style=False),
            encoding="utf-8",
        )

    # Materialize explicit topology graphs for key architectures
    topo_specs = [
        ("heavy_hex_156", 156, False),
        ("heavy_hex_120", 120, False),
        ("crystal_20", 20, False),
        ("crystal_54", 54, False),
        ("kagome_32", 32, True),
        ("ring_8", 8, True),
        ("grid_84", 84, False),
        ("sycamore_53", 54, False),
        ("willow_105", 105, False),
        ("tetron_8", 8, False),
        ("all_to_all", 0, False),
    ]
    for tname, nq, directed in topo_specs:
        edges = (
            [[u, v] for u, v in _build_parametric_topology(tname, nq, directed=True)]
            if nq > 0
            else []
        )
        t_data = {
            "name": tname,
            "qubits": nq,
            "directed": directed,
            "edges": edges,
        }
        (topologies_dir / f"{tname}.yaml").write_text(
            yaml.safe_dump(t_data, sort_keys=False, default_flow_style=True),
            encoding="utf-8",
        )

    return len(chips)


if __name__ == "__main__":
    count = materialize_registry()
    print(f"Materialized {count} QPU chip profiles into {CHIPS_DIR}")
