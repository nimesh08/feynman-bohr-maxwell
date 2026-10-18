# Contributing to Feynman–Bohr–Maxwell

Thank you for contributing to the **Feynman–Bohr–Maxwell (`fbm`)** quantum compiler stack! This guide walks through setting up your development environment and extending each tier of the stack:

1. Adding a **Bohr SSA DAG Optimization Pass** (`src/bohr/passes/`)
2. Adding a **Hardware QPU Profile & Topology** (`src/maxwell/registry/`)
3. Adding a **Target Code Dialect Emitter** (`src/maxwell/emit/`)
4. Adding a **Rule-5 Verbatim Cloud Adapter** (`src/maxwell_submit/adapters/`)

---

## 1. Development Environment Setup

```bash
git clone https://github.com/nimesh08/feynman-bohr-maxwell.git
cd feynman-bohr-maxwell
python -m pip install --upgrade pip
pip install -e ".[dev,docs]"
```

Run the verification suite before submitting a pull request:

```bash
pytest -v
ruff check src tests
mypy src
```

---

## 2. Adding a Bohr SSA DAG Optimization Pass

All middle-end passes operate on `BohrProgram` in `src/bohr/ir.py`, which wraps a `rustworkx.PyDAG`.

1. **Preserve the Linear Quantum SSA Invariant**:
   - Every operation node consumes `in_tokens` and produces `out_tokens` of equal arity (`len(qubits)`).
   - Never duplicate a quantum SSA token across multiple consumers (no-cloning: `in_degree <= 1` and `out_degree <= 1` per wire port).
2. **Implement the Pass Function**:
   - Create a module in `src/bohr/passes/` exposing `def run(program: BohrProgram) -> int`, returning the integer count of graph mutations performed.
   - Register the pass in `src/bohr/passes/pipeline.py` at the appropriate optimization level (`-O1`, `-O2`, or `-O3`).
   - Always verify `program.verify_ssa()` in unit tests and check exact unitary equivalence against the unoptimized circuit.

---

## 3. Adding a Hardware QPU Profile (`schema_version: 2`)

Hardware targets are pure data files in `src/maxwell/registry/chips/<chip_name>.yaml` and `src/maxwell/registry/topologies/<topology_name>.yaml`. No compiler pass or verifier rule branches on a hardcoded chip name.

1. **Topology Definition (`src/maxwell/registry/topologies/<name>.yaml`)**:
   - Specify `name`, `qubits`, `all_to_all`, `directed`, and `edges` (list of `[u, v]` pairs), plus optional 2D `coordinates` (in $\mu\text{m}$ for neutral-atom Rydberg blockade scheduling).
2. **Chip Profile (`src/maxwell/registry/chips/<name>.yaml`)**:
   - Follow `schemas/chip_registry_v2.schema.json` (`schema_version: 2`).
   - Specify `native_gates`, `entangler`, `basis` (`zsx`, `u1q_rz`, `prx`, `phased_xz`, `gpi`, `rx_pi2_rz`, `discrete`), `virtual_z` (`explicit`, `absorbed`, `none`), `calibration`, and `submit`.
3. **Validate**:
   - Run `pytest tests/test_maxwell_registry.py` to validate schema conformance and compile test circuits onto the new target.

---

## 4. Adding a Target Dialect Emitter

1. Add your emitter function in `src/maxwell/emit/` taking `(program: MaxwellProgram, chip: ChipProfile) -> str`.
2. Register the dialect name in `src/maxwell/emit/__init__.py` (`SUPPORTED_DIALECTS`).
3. Ensure the generated artifact has its exact UTF-8 SHA-256 digest recorded in `manifest["artifact_sha256"]`.

---

## 5. Adding a Rule-5 Cloud Adapter

Every cloud adapter in `src/maxwell_submit/adapters/` must obey **Rule 5 (Zero Rewiring / Verbatim Execution)**:
- Never invoke a vendor compiler pass that re-routes qubits or replaces native gates (e.g., never import `qiskit.transpile`, always wrap AWS Braket OpenQASM 3.0 in `#pragma braket verbatim`, and always pass `"no-opt": True` on Azure Quantum).
- Reconstruct the returned measurement counts through `maxwell_submit.histogram` so bit ordering (`<c[B-1]...c[0]>`), `index_base`, `relabel`, and `post_select` are handled uniformly.
