# Maxwell (`.mxw`) Physical Hardware ISA Specification

**Maxwell** is the hardware-targeted backend compiler and verifier of the `fbm` stack. It transforms an optimized `BohrProgram` into a physical `MaxwellProgram` verified against a specific QPU's coupling topology, calibrated gate error rates, native 1Q/2Q gate basis, and timing constraints.

## 1. Initial Placement (`greedy_seed` + `VF2PostLayout`)

1. **Defect-Aware Topology Filtering**: Removes `missing_qubits` and `missing_edges` from the target chip's coupling graph and weights every physical edge by $-\ln(1 - \epsilon_{2Q}(u, v))$.
2. **Interaction-Weighted Greedy Seed**: Places high-interaction logical qubit pairs onto connected, low-error physical regions.
3. **`VF2PostLayout` Zero-SWAP Isomorphism**: When the logical interaction graph has $\le 24$ active qubits, searches for an exact subgraph isomorphism in the physical coupling graph that minimizes total expected two-qubit log-infidelity with **0 SWAPs**.

## 2. 16-Trial Parallel LightSABRE Routing & Modality Passes

- **All-to-All Fast Path**: On `all_to_all` topologies (`ionq_*`, `quantinuum_*`, `aqt_*`), emits **0 SWAPs**.
- **16-Trial Bidirectional LightSABRE**: Evaluates 16 diverse initial trials with calibration-weighted shortest-path distances, extended-set lookahead ($W_{\text{ext}} = 0.5$), and per-qubit depth decay factors.
- **Deferred Measurement Rewrite (`W7: none`)**: Automatically rewrites mid-circuit measurement + classical feedforward (`if (c[k]) U`) into coherent controlled operations + terminal measurement on targets without mid-circuit feedforward hardware.
- **Rydberg Blockade Radius ($R_b$) Conflict Coloring**: Partitions parallel two-qubit gates on neutral-atom arrays into conflict-free time steps whenever Euclidean atom distance is within the blockade radius $R_b$.

## 3. Exact Cartan $\mathbf{SU}(4)$ KAK & $\mathbf{SU}(2)$ Euler Synthesis

- **Post-Routing `-O3` KAK Consolidation**: Fuses routed `SWAP` gates with adjacent two-qubit operations on the same physical edge $(p, q)$ before basis synthesis (e.g., reducing $\text{SWAP} \cdot \text{CX}$ to 2 `cz` gates or 1 `iswap`).
- **10 Native 2Q Entangler Decompositions**: Synthesizes arbitrary $\mathbf{SU}(4)$ blocks into `cx`, `cz`, `iswap`, `sqrt_iswap`, `syc`, directed `ecr` (reversing edge orientation via $\text{SWAP} \cdot U \cdot \text{SWAP}$), `zz`, `rzz`, `ms` / `rxx`, and `sqrt_swap`.
- **7 Native 1Q Euler Bases**: Synthesizes arbitrary $\mathbf{SU}(2)$ unitaries into `zsx` ($R_z \cdot \sqrt{X} \cdot R_z \cdot \sqrt{X} \cdot R_z$), `u1q_rz`, `prx`, `phased_xz`, `gpi` (`gpi` + `gpi2`), `rx_pi2_rz`, or Solovay–Kitaev `discrete` Clifford+T sequences.
- **Virtual-$Z$ Pass**: Tracks $R_z(\alpha)$ frame updates in software (`0 ns` duration when `virtual_z: explicit`, or absorbed directly into the azimuthal phase $\phi \mapsto \phi + \alpha$ of subsequent `prx`/`u1q`/`phased_xz`/`gpi` pulses when `virtual_z: absorbed`).

## 4. Physical Verifier (`W1–W9`) & 15 Dialect Emitters

Every compiled `MaxwellProgram` is checked against rules `W1` through `W9` (`maxwell.verify.verifier.verify_maxwell`) and optional exact $N \le 10$ unitary equivalence up to initial/final layout permutations (`maxwell.verify.equivalence.verify_unitary_equivalence`), then emitted to any of 15 dialects (`mxw`, `qasm3`, `qasm2`, `qasm3-ibm`, `qasm3-braket`, `qasm2-hqs`, `qir-base`, `qir-adaptive`, `cirq-json`, `aqt-json`, `ionq-json`, `iqm-json`, `quil`, `pasqal-pulser`, `ahs-json`, `blackbird`, `perceval`, `bqm-json`) along with a cryptographically hashed `.manifest.json`.
