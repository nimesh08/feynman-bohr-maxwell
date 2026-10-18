# Feynman–Bohr–Maxwell (`fbm`) Quantum Compiler Stack

Welcome to the documentation for **Feynman–Bohr–Maxwell (`fbm`)**, an open-source, strictly modular three-tier quantum compiler stack and multi-cloud execution toolkit targeting **60+ physical quantum processing units (QPUs)** across **8 hardware modalities** and **19 vendors**.

## Architecture Overview

The compiler pipeline is organized into four clean, decoupled packages that communicate via human-readable text formats and JSON Schema–validated intermediate representations:

1. **[Feynman (`.fyn`)](feynman_spec.md)** — High-level quantum programming language featuring state-vector (`ket`) preparation, verified unitary `operator` matrix literals, reversible `compute { ... } action { ... }` automatic Bennett uncomputation, gate modifiers (`inverse`, `ctrl(k)`, `pow(k)`), and native Hamiltonian / analog primitives (`ising_minimize`, `rydberg_evolve`).
2. **[Bohr (`.bhr` / `.bhr.json`)](bohr_spec.md)** — Hardware-agnostic **Linear Quantum Static Single Assignment (SSA)** intermediate representation backed by `rustworkx.PyDAG`. Enforces strict no-cloning wire linearity (`in_degree <= 1`, `out_degree <= 1`) and executes a **16-round fixed-point optimization loop** (`-O0` through `-O3`) including $\mathbf{SU}(2)$ 1Q fusion, ZX phase-polynomial synthesis, and pre-routing $\mathbf{SU}(4)$ Cartan KAK consolidation.
3. **[Maxwell (`.mxw`)](maxwell_spec.md)** — Physical hardware compiler and verifier targeting [60 QPU profiles](hardware_matrix.md) (`schema_version: 2`). Performs `VF2PostLayout` exact subgraph isomorphism placement, 16-trial parallel **LightSABRE** routing, post-routing `-O3` KAK block consolidation, exact $\mathbf{SU}(4)$ Weyl synthesis across **10 native 2Q entanglers**, $\mathbf{SU}(2)$ Euler synthesis across **7 native 1Q bases** with Virtual-$Z$ tracking, `W1–W9` physical rule verification, and code generation across **15 hardware dialects**.
4. **[`maxwell_submit`](cloud_submission.md)** — Pre-flight safety gate (`check_gate`), cost guard (`--max-cost-usd`), **Rule-5 zero-rewiring verbatim cloud adapters** (AWS Braket, Azure Quantum, Google Quantum AI, IBM Quantum `SamplerV2` & REST, AQT Arnica, Alice & Bob Felis), offline golden cassette replay, and local statevector/noise simulation with canonical big-endian histograms.

## Navigation

- **[Quickstart Guide](quickstart.md)** — Install `fbm`, compile a `.fyn` program, verify unitary equivalence, and simulate or submit to hardware.
- **[Feynman Language Specification](feynman_spec.md)** — EBNF grammar, semantics, `F1–F6` static verifier rules, and Bennett uncomputation.
- **[Bohr SSA IR Specification](bohr_spec.md)** — Linear Quantum SSA graph invariants, `.bhr` & `.bhr.json` formats, OpenQASM importer, and 8 optimization passes.
- **[Maxwell Physical ISA Specification](maxwell_spec.md)** — `VF2PostLayout`, LightSABRE routing, Cartan KAK & Euler synthesis, `W1–W9` verifier, and 15 dialect emitters.
- **[60-QPU Hardware Matrix](hardware_matrix.md)** — Full catalog of supported superconducting, trapped-ion, neutral-atom, photonic, silicon-spin, cat-qubit, topological, and quantum-annealing targets.
- **[Cloud Submission & Rule-5 Verbatim Execution](cloud_submission.md)** — 7-point safety gate, redacted `ApiKey`, and zero-rewiring cloud execution.
- **[CLI, Python API & JSON-RPC Reference](api_reference.md)** — Reference for `fbm`, `feynmanc`, `bohrc`, `maxwellc`, `maxwell-submit`, and `fbm serve`.
- **[Benchmarks & Metrics](benchmarks.md)** — Canonical `.fyn` benchmark circuits and cross-modality `-O3` resource metrics.
