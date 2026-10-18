# Feynman–Bohr–Maxwell Quantum Compiler Stack

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Modalities: 8+](https://img.shields.io/badge/Modalities-8%2B-8A2BE2.svg)](#hardware-registry-coverage)

**Feynman–Bohr–Maxwell (`fbm`)** is an open-source, modular three-tier quantum compiler stack and verbatim cloud execution engine designed in the spirit of **LLVM** and **Horizon Quantum Computing's Triple Alpha** architecture.

Every compiler tier has a standalone command-line tool, a strictly-typed Python API, a human-readable text representation (`.fyn`, `.bhr`, `.mxw`), and a JSON Schema wire contract (`.bhr.json`, `.mxw.json`, `.manifest.json`). External language SDKs (JavaScript/TypeScript, Rust, Go, or web circuit editors) can target **Bohr IR** directly or invoke the built-in `fbm serve` HTTP/JSON-RPC server without re-implementing graph optimizations, qubit routing, KAK/Euler synthesis, or cloud vendor submission protocols.

---

## Architecture Overview

1. **Front-End — `Feynman` (`.fyn` / `feynmanc`)**:
   - High-level state- and operator-first quantum language with formal EBNF grammar (`src/feynman/grammar.lark`).
   - Static semantic and unitarity verifier (`F1–F6`) checking $\lVert U^\dagger U - I \rVert_F < 10^{-10}$ on custom matrix literals, $2^n$ ket dimensions, disjoint qubit wires (no-cloning), and reversible block purity.
   - Composable modifiers (`inverse`, `ctrl(k)`, `pow(k)`), automatic Bennett pebble-game ancilla uncomputation (`compute { ... } action { ... }`), and domain-specific Hamiltonian primitives (`ising_minimize`, `rydberg_evolve`).

2. **Middle-End — `Bohr` (`.bhr` / `.bhr.json` / `bohrc`)**:
   - Linear Quantum Static Single Assignment (SSA) Directed Acyclic Graph (DAG) backed by `rustworkx.PyDAG`, enforcing explicit qubit wire tokens (`in_degree <= 1`, `out_degree <= 1`).
   - Lossless `.bhr` text and `.bhr.json` JSON serializer/parser, plus an OpenQASM 2.0 / 3.0 (`.qasm`) importer for cross-vendor retargeting.
   - 16-round fixed-point optimization pipeline (`-O0` through `-O3`):
     1. Constant propagation and zero-angle gate pruning
     2. Adjoint / inverse gate pair cancellation ($G \cdot G^\dagger = I$)
     3. Coaxial rotation merging ($R_\alpha(\theta_1) R_\alpha(\theta_2) \to R_\alpha((\theta_1 + \theta_2) \bmod 2\pi)$)
     4. Pauli and diagonal commutation push through `CX` and `CZ`
     5. ZX phase-polynomial / $\mathbb{F}_2$ parity phase-gadget synthesis
     6. Maximal 1Q run fusion into canonical $\mathbf{SU}(2)$ $U_3(\theta, \phi, \lambda)$
     7. Pre-routing 2Q $\mathbf{SU}(4)$ KAK block consolidation
     8. Dead-gate elimination of pure $Z$-diagonal operations before measurement

3. **Back-End — `Maxwell` (`.mxw` / `.mxw.json` / `maxwellc`)**:
   - **Hardware Registry (`schema_version: 2`)**: 60 QPU chip profiles across 8 quantum modalities and 19+ hardware vendors (`src/maxwell/registry/chips/*.yaml`).
   - **Initial Placement**: Calibration-weighted greedy seed + bidirectional SABRE layout + `VF2PostLayout` exact 0-SWAP subgraph isomorphism.
   - **Routing & Scheduling**: 16-trial parallel LightSABRE with extended lookahead and decay penalty, 0-SWAP virtual wire relabeling on `all_to_all` topologies, Deferred Measurement rewriting for `W7: none` targets, and neutral-atom Rydberg blockade radius $R_b$ conflict graph coloring.
   - **Post-Routing `-O3` KAK Consolidation**: Fuses routed `SWAP` gates with adjacent 2Q unitaries on the same physical edge before basis synthesis.
   - **Exact Mathematical Synthesis**: Cartan $\mathbf{SU}(4)$ Weyl chamber decomposition across 10 native entanglers (`cx`, `cz`, `iswap`, `sqrt_iswap`, `syc`, directed `ecr`, `zz`, `rxx`, `ms`, `sqrt_swap`, plus fractional `rzz`) and 1Q Euler synthesis across 7 native bases (`zsx`, `u1q_rz`, `prx`, `phased_xz`, `gpi`, `rx_pi2_rz`, `discrete`) with explicit (`0 ns` `rz`) and absorbed (phase-shifted) Virtual-$Z$ tracking.
   - **Verification & Emission**: Static hardware contract verifier (`W1–W9`), exact unitary equivalence checker ($N \le 10$, fidelity $\ge 1 - 10^{-9}$ under layout permutation), and 14 target emitters (`mxw`, `qasm3`, `qasm2`, `qasm3-ibm`, `qasm3-braket`, `qasm2-hqs`, `qir-base`, `qir-adaptive`, `cirq-json`, `aqt-json`, `quil`, `ahs-json`, `blackbird`, `bqm-json`) with SHA-256 `.manifest.json`.

4. **Execution Engine — `maxwell_submit` (`maxwell-submit`)**:
   - Redacted `ApiKey` credential resolver (`--api-key-file`, `--api-key-stdin`, environment variables).
   - 7-point `check_gate` pre-flight safety and USD/HQC budget guard (`--max-cost-usd`).
   - Rule-5 verbatim cloud adapters (`braket`, `azure`, `google`, `ibm`, `ibm_rest`, `aqt`, `alicebob`), deterministic `cassette` replay, built-in exact/noisy `local` simulator, and big-endian `<c[B-1]...c[0]>` histogram reconstructor.

---

## Quickstart

### Installation

```bash
pip install -e ".[dev]"
```

### Command-Line Toolchain

```bash
# 1. Inspect available QPU chips across all modalities
fbm chips

# 2. Step-by-step compilation pipeline (Feynman -> Bohr -> Maxwell)
feynmanc examples/bell_2q.fyn -o bell.bhr
bohrc bell.bhr -O3 -o bell.opt.bhr
maxwellc bell.opt.bhr --chip ibm_fez -O3 --emit qasm3-ibm -o bell.ibm.qasm

# 3. Unified one-shot compile, verify, and simulate
fbm compile examples/grover_3q_101.fyn --chip quantinuum_h2_1 -O3 --emit qasm2-hqs -o grover.qasm
fbm run examples/grover_3q_101.fyn --chip ibm_fez --mode local --shots 1024

# 4. Run cross-modality benchmark suite
fbm benchmark

# 5. Start the HTTP / JSON-RPC compiler server for external JS/TS/Rust SDKs
fbm serve --host 127.0.0.1 --port 8080
```

---

## Hardware Registry Coverage

| Modality | Vendors | Shipped QPU Profiles | Primary Entanglers |
| :--- | :--- | :--- | :--- |
| **Superconducting Transmon** | IBM, Google, Rigetti, IQM | `ibm_fez`, `ibm_kingston`, `ibm_marrakesh`, `ibm_aachen`, `ibm_boston`, `ibm_pittsburgh`, `ibm_berlin`, `ibm_miami`, `ibm_phoenix`, `google_sycamore`, `google_willow`, `rigetti_ankaa_3`, `iqm_garnet`, `iqm_emerald`, ... | `cz`, `rzz`, `syc`, `sqrt_iswap`, `iswap` |
| **Superconducting Coaxmon** | OQC | `oqc_toshiko` (32Q Kagome), `oqc_lucy` (8Q) | Directed `ecr` |
| **Superconducting Bosonic Cat** | Alice & Bob | `alicebob_boson_4`, `alicebob_emu_6q_physical`, `alicebob_graphene` | Bias-preserving `cx` |
| **Trapped Ion** | IonQ, Quantinuum, AQT | `ionq_forte_1`, `ionq_aria_1`, `ionq_tempo`, `quantinuum_h2_1`, `quantinuum_helios_1`, `aqt_ibex_q1`, `aqt_pine`, `aqt_marmot`, ... | `zz`, `rzz`, `ms`, `rxx` |
| **Neutral Atom** | QuEra, Pasqal, Atom Computing | `quera_gemini`, `quera_aquila`, `pasqal_fresnel`, `pasqal_orion`, `atom_phoenix`, `atom_rose` | Rydberg blockade `cz` & analog pulse |
| **Photonic (DV & CV)** | Quandela, Xanadu | `quandela_ascella`, `quandela_belenos`, `xanadu_borealis`, `xanadu_x8` | Heralded `cz`/`cx`, `BSgate` |
| **Silicon Spin** | Intel, QuTech, Diraq | `intel_tunnel_falls`, `qutech_spin_4`, `qutech_starmon_7`, `diraq_sige_6` | Exchange `sqrt_swap`, `cz` |
| **Diamond NV & Majorana & Annealing** | Quantum Brilliance, QuTech, Microsoft, D-Wave | `qb_qdk_2`, `qutech_nv_center_5`, `microsoft_majorana_1`, `dwave_advantage_system4_1`, `dwave_advantage2_prototype2_6` | Hyperfine `cz`, Parity $M_{ZZ}$, Ising $J_{ij}$ |

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
