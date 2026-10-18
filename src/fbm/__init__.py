"""Feynman–Bohr–Maxwell (`fbm`): Three-tier open-source quantum compiler and execution stack."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bohr import BohrDAG, optimize_bohr
from bohr.qasm_frontend import parse_qasm_to_bohr
from feynman import compile_feynman_to_bohr
from maxwell import MaxwellCompileResult, compile_bohr_to_maxwell
from maxwell.registry.loader import list_chip_ids, load_chip_profile
from maxwell_submit import SimulationResult, simulate_maxwell_program

__version__ = "1.0.0"

__all__ = [
    "BohrDAG",
    "EndToEndCompileResult",
    "MaxwellCompileResult",
    "SimulationResult",
    "__version__",
    "compile_and_simulate",
    "compile_bohr_to_maxwell",
    "compile_feynman_to_bohr",
    "compile_source_to_maxwell",
    "list_chip_ids",
    "load_chip_profile",
    "optimize_bohr",
]


@dataclass
class EndToEndCompileResult:
    """Complete compilation result across Feynman -> Bohr -> Maxwell."""

    bohr_raw: BohrDAG
    bohr_opt: BohrDAG
    maxwell_result: MaxwellCompileResult


def compile_source_to_maxwell(
    source_text: str,
    target_chip: str = "ibm_heron_r2",
    source_format: str = "feynman",
    opt_level: int = 3,
    dialect: str | None = None,
    seed: int = 42,
    check_equivalence: bool = True,
) -> EndToEndCompileResult:
    """Compile Feynman (`.fyn`) or OpenQASM (`.qasm`) source to a hardware-verified Maxwell program."""
    fmt = source_format.lower().strip()
    if fmt in ("feynman", "fyn", ".fyn"):
        bohr_raw = compile_feynman_to_bohr(source_text)
    elif fmt in ("qasm", "openqasm", ".qasm"):
        bohr_raw = parse_qasm_to_bohr(source_text)
    else:
        raise ValueError(f"Unsupported source_format '{source_format}'. Expected 'feynman' or 'qasm'.")

    bohr_opt = optimize_bohr(bohr_raw, opt_level=opt_level)
    mxw_res = compile_bohr_to_maxwell(
        bohr_opt,
        target_chip=target_chip,
        opt_level=opt_level,
        dialect=dialect,
        seed=seed,
        check_equivalence=check_equivalence,
    )
    return EndToEndCompileResult(
        bohr_raw=bohr_raw,
        bohr_opt=bohr_opt,
        maxwell_result=mxw_res,
    )


def compile_and_simulate(
    source_text: str,
    target_chip: str = "ibm_heron_r2",
    source_format: str = "feynman",
    opt_level: int = 3,
    shots: int = 1024,
    noisy: bool = False,
    seed: int = 42,
) -> tuple[EndToEndCompileResult, SimulationResult]:
    """Compile source through Feynman -> Bohr -> Maxwell and run the local simulator."""
    compiled = compile_source_to_maxwell(
        source_text=source_text,
        target_chip=target_chip,
        source_format=source_format,
        opt_level=opt_level,
        seed=seed,
        check_equivalence=True,
    )
    sim = simulate_maxwell_program(
        compiled.maxwell_result.program,
        shots=shots,
        noisy=noisy,
        seed=seed,
    )
    return compiled, sim
