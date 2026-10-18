# Changelog

All notable changes to the `feynman-bohr-maxwell` quantum compiler stack are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-10-18

### Added
- **Language 1 (`feynman` / `feynmanc`)**:
  - Formal EBNF grammar (`grammar.lark`) and source-span parser for `.fyn` programs.
  - Static semantic, dimension, and unitarity verifier (`F1–F6`) checking $\lVert U^\dagger U - I \rVert_F < 10^{-10}$, $2^n$ ket dimensions, disjoint qubit wires (no-cloning), and reversible block purity.
  - Composable quantum modifiers (`inverse`, `ctrl(k)`, `pow(k)`), automatic Bennett pebble-game uncomputation (`compute { ... } action { ... }`), and analog Hamiltonian primitives (`ising_minimize`, `rydberg_evolve`).
- **Language 2 (`bohr` / `bohrc`)**:
  - Linear Quantum SSA DAG intermediate representation backed by `rustworkx.PyDAG`.
  - Lossless `.bhr` text and `.bhr.json` JSON Schema wire codec, plus OpenQASM 2.0 and 3.0 (`.qasm`) frontend importer.
  - 16-round fixed-point optimization loop (`-O0` through `-O3`): constant folding, adjoint pair cancellation, coaxial rotation merging, Pauli/diagonal commutation push through CX/CZ, ZX phase-polynomial synthesis, maximal 1Q $\mathbf{SU}(2)$ run fusion, pre-routing 2Q $\mathbf{SU}(4)$ KAK consolidation, and pre-measurement dead-gate pruning.
- **Language 3 (`maxwell` / `maxwellc`)**:
  - Hardware registry (`schema_version: 2`) spanning 8 quantum computing modalities, 19+ hardware vendors, and 60 QPU chip profiles (`src/maxwell/registry/chips/*.yaml`) with coupling topologies (`src/maxwell/registry/topologies/*.yaml`).
  - Calibration-weighted greedy seed placement, bidirectional SABRE layout refinement, and `VF2PostLayout` exact 0-SWAP subgraph isomorphism.
  - 16-trial parallel LightSABRE routing with extended lookahead and decay penalty, 0-SWAP virtual wire relabeling on `all_to_all` topologies, Deferred Measurement rewriting for `W7: none` targets, and neutral-atom Rydberg blockade radius $R_b$ conflict graph coloring.
  - Post-routing `-O3` 2Q KAK block consolidation absorbing routed `SWAP` gates into adjacent 2Q unitaries.
  - Exact 2Q Cartan $\mathbf{SU}(4)$ Weyl chamber synthesis across 10 native entanglers (`cx`, `cz`, `iswap`, `sqrt_iswap`, `syc`, directed `ecr`, `zz`, `rxx`, `ms`, `sqrt_swap`, plus fractional `rzz`) and 1Q ZYZ/ZXZ Euler synthesis across 7 native bases (`zsx`, `u1q_rz`, `prx`, `phased_xz`, `gpi`, `rx_pi2_rz`, `discrete`) with explicit and absorbed Virtual-$Z$ frame tracking.
  - Static hardware contract verifier (`W1–W9`) and exact unitary equivalence checker ($N \le 10$, fidelity $\ge 1 - 10^{-9}$ under layout permutation).
  - 14 target code emitters (`mxw`, `qasm3`, `qasm2`, `qasm3-ibm`, `qasm3-braket`, `qasm2-hqs`, `qir-base`, `qir-adaptive`, `cirq-json`, `aqt-json`, `quil`, `ahs-json`, `blackbird`, `bqm-json`) with SHA-256 sidecar `.manifest.json`.
- **Cloud Submission Engine (`maxwell_submit` / `maxwell-submit`)**:
  - Redacted `ApiKey` credential resolver (`--api-key-file`, `--api-key-stdin`, environment variables).
  - 7-point `check_gate` pre-flight safety and USD/HQC cost cap guard.
  - Rule-5 verbatim cloud adapters (`braket`, `azure`, `google`, `ibm`, `ibm_rest`, `aqt`, `alicebob`), deterministic `cassette` replay, built-in exact/noisy `local` simulator, and big-endian histogram canonicalizer.
- **Unified CLI & Server (`fbm`)**:
  - `fbm compile`, `fbm benchmark`, `fbm chips`, `fbm verify`, `fbm run`, and `fbm serve` HTTP/JSON-RPC daemon for external JavaScript/TypeScript, Go, and Rust SDKs.
