"""FBM: Unified Feynman-Bohr-Maxwell Quantum Compiler Toolchain."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bohr import (
    BohrProgram,
    dump_bhr,
    dump_bhr_json,
    load_bhr,
    load_bhr_json,
    optimize_bohr,
    parse_qasm_to_bohr,
)
from feynman import compile_feynman_to_bohr
from maxwell import (
    MaxwellCompileResult as MaxwellCompilationResult,
)
from maxwell import (
    compile_bohr_to_maxwell,
    list_chip_ids,
    load_chip,
)
from maxwell_submit import (
    SimulationResult,
    SubmissionReceipt,
    simulate_maxwell_program,
    submit_artifact,
)

__version__ = "0.2.0"

__all__ = [
    "BenchmarkEntry",
    "DEFAULT_BENCHMARK_CHIPS",
    "FBMCompilationResult",
    "SubmissionReceipt",
    "__version__",
    "compile_and_simulate",
    "compile_source_to_maxwell",
    "list_chip_ids",
    "load_chip",
    "run_benchmark_suite",
    "submit_artifact",
]

BENCHMARK_FILENAMES: tuple[str, ...] = (
    "bell_2q.fyn",
    "ghz_8q.fyn",
    "grover_3q_101.fyn",
    "bv_5q_s1011.fyn",
    "qft_4q_roundtrip.fyn",
    "tfim_4q_trotter.fyn",
    "complex_teleported_grover_6q.fyn",
)


@dataclass
class FBMCompilationResult:
    """Complete compilation bundle across Feynman, Bohr, and Maxwell layers."""

    bohr_program: BohrProgram
    optimized_bohr_program: BohrProgram
    maxwell_result: MaxwellCompilationResult

    @property
    def bhr_text(self) -> str:
        return dump_bhr(self.optimized_bohr_program)

    @property
    def bhr_json(self) -> str:
        return dump_bhr_json(self.optimized_bohr_program)


@dataclass(frozen=True)
class BenchmarkEntry:
    """Metrics for a single (benchmark_circuit, target_chip) compilation & simulation run."""

    circuit: str
    chip: str
    modality: str
    logical_qubits: int
    bohr_ops_pre_opt: int
    bohr_ops_post_opt: int
    maxwell_1q_gates: int
    maxwell_2q_gates: int
    routing_swaps: int
    circuit_depth: int
    duration_ns: float
    estimated_fidelity: float
    top_outcomes: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "circuit": self.circuit,
            "chip": self.chip,
            "modality": self.modality,
            "logical_qubits": self.logical_qubits,
            "bohr_ops_pre_opt": self.bohr_ops_pre_opt,
            "bohr_ops_post_opt": self.bohr_ops_post_opt,
            "maxwell_1q_gates": self.maxwell_1q_gates,
            "maxwell_2q_gates": self.maxwell_2q_gates,
            "routing_swaps": self.routing_swaps,
            "circuit_depth": self.circuit_depth,
            "duration_ns": self.duration_ns,
            "estimated_fidelity": self.estimated_fidelity,
            "top_outcomes": self.top_outcomes,
        }


def compile_source_to_maxwell(
    source: str | Path | dict[str, Any],
    target_chip: str = "ibm_fez",
    opt_level: int = 3,
    dialect: str | None = None,
    seed: int = 42,
    shots: int = 1024,
    check_equivalence: bool = True,
) -> FBMCompilationResult:
    """Compile Feynman (.fyn), OpenQASM (.qasm), or Bohr (.bhr / .bhr.json) to Maxwell."""
    if isinstance(source, dict):
        bohr_prog = load_bhr_json(source)
    elif isinstance(source, Path) or (
        isinstance(source, str)
        and "\n" not in source
        and len(source) < 260
        and Path(source).exists()
    ):
        p = Path(source)
        text = p.read_text(encoding="utf-8")
        if p.name.endswith(".bhr.json") or p.suffix == ".json":
            bohr_prog = load_bhr_json(text)
        elif p.suffix == ".qasm":
            bohr_prog = parse_qasm_to_bohr(text)
        elif p.suffix == ".bhr":
            bohr_prog = load_bhr(text)
        else:
            bohr_prog = compile_feynman_to_bohr(text, filename=str(p))
    else:
        text = str(source)
        stripped = text.lstrip()
        if stripped.startswith("{"):
            bohr_prog = load_bhr_json(text)
        elif stripped.startswith("OPENQASM"):
            bohr_prog = parse_qasm_to_bohr(text)
        elif stripped.startswith("bohr"):
            bohr_prog = load_bhr(text)
        else:
            bohr_prog = compile_feynman_to_bohr(text)

    opt_bohr = optimize_bohr(bohr_prog, opt_level=opt_level)
    mxw_res = compile_bohr_to_maxwell(
        opt_bohr,
        chip_name=target_chip,
        opt_level=opt_level,
        dialect=dialect,
        seed=seed,
        shots=shots,
        check_equivalence=check_equivalence,
    )
    return FBMCompilationResult(
        bohr_program=bohr_prog,
        optimized_bohr_program=opt_bohr,
        maxwell_result=mxw_res,
    )


def compile_and_simulate(
    source: str | Path | dict[str, Any],
    target_chip: str = "ibm_fez",
    opt_level: int = 3,
    shots: int = 1024,
    noisy: bool = False,
    seed: int = 42,
) -> tuple[FBMCompilationResult, SimulationResult]:
    """Compile a program end-to-end and run the Maxwell statevector/noise simulator."""
    compiled = compile_source_to_maxwell(
        source=source,
        target_chip=target_chip,
        opt_level=opt_level,
        seed=seed,
        shots=shots,
    )
    sim = simulate_maxwell_program(
        compiled.maxwell_result.program,
        manifest=compiled.maxwell_result.manifest,
        shots=shots,
        noisy=noisy,
        seed=seed,
    )
    return compiled, sim


DEFAULT_BENCHMARK_CHIPS: tuple[str, ...] = (
    "ibm_fez",
    "rigetti_ankaa_3",
    "ionq_forte_1",
    "quantinuum_h2_1",
    "quera_gemini",
    "quandela_belenos",
    "intel_tunnel_falls",
    "qutech_nv_center_5",
    "alicebob_emu_6q_physical",
    "microsoft_majorana_1",
    "dwave_advantage_system4_1",
)


def run_benchmark_suite(
    chips: Sequence[str] | None = None,
    opt_level: int = 3,
    shots: int = 1024,
    examples_dir: Path | None = None,
    circuits: Sequence[str] | None = None,
) -> list[BenchmarkEntry]:
    """Run the 7-circuit cross-modality benchmark suite across the requested target chips."""
    target_chips = list(chips) if chips else list(DEFAULT_BENCHMARK_CHIPS)
    target_circuits = list(circuits) if circuits else list(BENCHMARK_FILENAMES)
    repo_examples = examples_dir or (Path(__file__).resolve().parents[2] / "examples")
    entries: list[BenchmarkEntry] = []

    for fname in target_circuits:
        norm_fname = fname if fname.endswith(".fyn") else f"{fname}.fyn"
        fpath = repo_examples / norm_fname
        if not fpath.exists():
            continue
        circuit_name = fpath.stem
        bohr_preview = compile_feynman_to_bohr(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        for chip_id in target_chips:
            chip_rec = load_chip(chip_id)
            if bohr_preview.num_qubits > chip_rec.qubits:
                continue
            check_eq = chip_rec.modality not in ("quantum_annealing", "topological", "photonic_cv")
            compiled = compile_source_to_maxwell(
                fpath,
                target_chip=chip_id,
                opt_level=opt_level,
                shots=shots,
                check_equivalence=check_eq,
            )
            sim = simulate_maxwell_program(
                compiled.maxwell_result.program,
                manifest=compiled.maxwell_result.manifest,
                shots=shots,
                seed=42,
            )
            metrics = compiled.maxwell_result.manifest.get("metrics") or {}
            top_probs = dict(sorted(sim.probabilities.items(), key=lambda kv: -kv[1])[:4])
            entries.append(
                BenchmarkEntry(
                    circuit=circuit_name,
                    chip=chip_rec.name,
                    modality=chip_rec.modality,
                    logical_qubits=compiled.bohr_program.num_qubits,
                    bohr_ops_pre_opt=len(compiled.bohr_program.ops),
                    bohr_ops_post_opt=len(compiled.optimized_bohr_program.ops),
                    maxwell_1q_gates=int(metrics.get("count_1q_pulse", 0)),
                    maxwell_2q_gates=int(metrics.get("count_2q", 0)),
                    routing_swaps=int(compiled.maxwell_result.routed_swaps),
                    circuit_depth=int(metrics.get("depth", 0)),
                    duration_ns=float(metrics.get("duration_ns", 0.0)),
                    estimated_fidelity=float(metrics.get("estimated_fidelity", 1.0)),
                    top_outcomes={k: round(v, 4) for k, v in top_probs.items()},
                )
            )
    return entries
