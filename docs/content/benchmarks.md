# Benchmark Circuits & Cross-Modality Metrics

The `examples/` directory provides seven canonical `.fyn` quantum benchmark circuits exercising state preparation, reversible Bennett uncomputation, multi-controlled synthesis, Quantum Fourier Transform inversion, Trotterized Ising evolution, and teleported Grover search.

## 1. Canonical Benchmark Suite (`examples/*.fyn`)

| Benchmark File | Qubits | Key Language & Compiler Features | Ideal Analytical Distribution (Big-Endian) |
| :--- | :---: | :--- | :--- |
| `examples/bell_2q.fyn` | 2Q | `h` + `cx`, 1Q Euler + 1-entangler KAK | $P(\texttt{"00"}) = 0.500,\; P(\texttt{"11"}) = 0.500$ |
| `examples/ghz_8q.fyn` | 8Q | `for` loop unrolling, tree/chain routing across sparse vs all-to-all topologies | $P(\texttt{"00000000"}) = 0.500,\; P(\texttt{"11111111"}) = 0.500$ |
| `examples/grover_3q_101.fyn` | 3Q | 2-iteration Grover search for $\|101\rangle$, `compute`/`action` Bennett uncomputation, `ctrl(2) z` | $P(\texttt{"101"}) = \frac{121}{128} \approx 0.9453125$, $P(x \neq \texttt{"101"}) = \frac{1}{128}$ |
| `examples/bv_5q_s1011.fyn` | 5Q | Bernstein–Vazirani hidden bitstring $s = \texttt{"1011"}$, star routing, Hadamard cancellation | $P(\texttt{"1011"}) = 1.0000$ |
| `examples/qft_4q_roundtrip.fyn` | 4Q | Custom `gate qft4` declaration + `inverse qft4` adjoint synthesis on $\|0101\rangle$ | $P(\texttt{"0101"}) = 1.0000$ |
| `examples/tfim_4q_trotter.fyn` | 4Q | 1D Transverse-Field Ising Trotter steps with fractional `rzz(0.8)` and `rx(0.6)` | Exact unitary statevector equivalence ($\ge 1 - 10^{-9}$) across all native bases |
| `examples/complex_teleported_grover_6q.fyn` | 6Q | Entangled Bell pair + 2-iteration Grover search on `q[2..4]` + workspace ancilla `q[5]` uncomputation | Marginalized $P(c_{2..4} = \texttt{"101"}) = \frac{121}{128} \approx 0.9453$, ancilla $P(c_5 = \texttt{"0"}) = 1.0000$ |

## 2. Running the Benchmark Suite

Run the cross-modality benchmark suite directly from the CLI across all 8 hardware modalities (11 representative chips by default):

```bash
fbm benchmark
```

Or compile, verify unitary equivalence, and simulate all seven benchmarks across all eight hardware modalities using `pytest`:

```bash
pytest tests/test_benchmarks_e2e.py -v
```

## 3. `-O3` Cross-Modality Benchmark Table (8 Modalities, 11 Chips)

Note: `(benchmark, chip)` pairs where the circuit's logical qubit count exceeds the target chip's capacity (e.g., 8-qubit `ghz_8q` on 5-qubit `qutech_nv_center_5` or 6-qubit `alicebob_emu_6q_physical`) are automatically skipped.

| Circuit | Target Chip | Modality | Q | Bohr Ops | 1Q | 2Q | SWAPs | Depth | Duration (ns) | Est. Fidelity |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bell_2q` | `ibm_fez` | `superconducting_transmon` | 2 | 4 -> 4 | 3 | 1 | 0 | 4 | 1372.0 | 0.9759 |
| `bell_2q` | `rigetti_ankaa_3` | `superconducting_transmon` | 2 | 4 -> 4 | 3 | 1 | 0 | 4 | 1152.0 | 0.9440 |
| `bell_2q` | `ionq_forte_1` | `trapped_ion` | 2 | 4 -> 4 | 7 | 1 | 0 | 6 | 1440000.0 | 0.9887 |
| `bell_2q` | `quantinuum_h2_1` | `trapped_ion` | 2 | 4 -> 4 | 3 | 1 | 0 | 4 | 450000.0 | 0.9963 |
| `bell_2q` | `quera_gemini` | `neutral_atom` | 2 | 4 -> 4 | 4 | 1 | 0 | 4 | 3500.0 | 0.9698 |
| `bell_2q` | `quandela_belenos` | `photonic` | 2 | 4 -> 4 | 3 | 1 | 0 | 4 | 1045.0 | 0.9506 |
| `bell_2q` | `intel_tunnel_falls` | `silicon_spin` | 2 | 4 -> 4 | 3 | 2 | 0 | 5 | 1180.0 | 0.9525 |
| `bell_2q` | `qutech_nv_center_5` | `diamond_nv` | 2 | 4 -> 4 | 4 | 1 | 0 | 4 | 1560.0 | 0.9433 |
| `bell_2q` | `alicebob_emu_6q_physical` | `superconducting_cat` | 2 | 4 -> 4 | 1 | 1 | 0 | 3 | 1350.0 | 0.9743 |
| `bell_2q` | `microsoft_majorana_1` | `topological` | 2 | 4 -> 4 | 1 | 1 | 0 | 3 | 1300.0 | 0.9998 |
| `bell_2q` | `dwave_advantage_system4_1` | `quantum_annealing` | 2 | 4 -> 4 | 1 | 1 | 0 | 3 | 1100.0 | 0.9762 |
| `ghz_8q` | `ibm_fez` | `superconducting_transmon` | 8 | 16 -> 16 | 15 | 7 | 0 | 8 | 1572.0 | 0.9018 |
| `ghz_8q` | `rigetti_ankaa_3` | `superconducting_transmon` | 8 | 16 -> 16 | 15 | 7 | 0 | 8 | 1376.0 | 0.7707 |
| `ghz_8q` | `ionq_forte_1` | `trapped_ion` | 8 | 16 -> 16 | 31 | 7 | 0 | 10 | 2910000.0 | 0.9512 |
| `ghz_8q` | `quantinuum_h2_1` | `trapped_ion` | 8 | 16 -> 16 | 15 | 7 | 0 | 8 | 1000000.0 | 0.9824 |
| `ghz_8q` | `quera_gemini` | `neutral_atom` | 8 | 16 -> 16 | 16 | 7 | 0 | 8 | 6500.0 | 0.8718 |
| `ghz_8q` | `quandela_belenos` | `photonic` | 8 | 16 -> 16 | 44 | 22 | 5 | 33 | 1560.0 | 0.6796 |
| `ghz_8q` | `intel_tunnel_falls` | `silicon_spin` | 8 | 16 -> 16 | 29 | 32 | 3 | 27 | 2120.0 | 0.7190 |
| `ghz_8q` | `microsoft_majorana_1` | `topological` | 8 | 16 -> 16 | 1 | 7 | 0 | 5 | 1700.0 | 0.9991 |
| `ghz_8q` | `dwave_advantage_system4_1` | `quantum_annealing` | 8 | 16 -> 16 | 1 | 7 | 0 | 5 | 1236.0 | 0.9037 |
| `grover_3q_101` | `ibm_fez` | `superconducting_transmon` | 3 | 86 -> 53 | 59 | 21 | 4 | 55 | 3724.0 | 0.9221 |
| `grover_3q_101` | `rigetti_ankaa_3` | `superconducting_transmon` | 3 | 86 -> 53 | 51 | 18 | 4 | 51 | 3576.0 | 0.7390 |
| `grover_3q_101` | `ionq_forte_1` | `trapped_ion` | 3 | 86 -> 53 | 54 | 17 | 0 | 49 | 14685000.0 | 0.9454 |
| `grover_3q_101` | `quantinuum_h2_1` | `trapped_ion` | 3 | 86 -> 53 | 29 | 17 | 0 | 35 | 4825000.0 | 0.9761 |
| `grover_3q_101` | `quera_gemini` | `neutral_atom` | 3 | 86 -> 53 | 32 | 18 | 0 | 38 | 29000.0 | 0.8737 |
| `grover_3q_101` | `quandela_belenos` | `photonic` | 3 | 86 -> 53 | 63 | 22 | 4 | 60 | 1920.0 | 0.7469 |
| `grover_3q_101` | `intel_tunnel_falls` | `silicon_spin` | 3 | 86 -> 53 | 63 | 44 | 4 | 82 | 4610.0 | 0.7200 |
| `grover_3q_101` | `qutech_nv_center_5` | `diamond_nv` | 3 | 86 -> 53 | 45 | 22 | 4 | 47 | 11720.0 | 0.7913 |
| `grover_3q_101` | `alicebob_emu_6q_physical` | `superconducting_cat` | 3 | 86 -> 53 | 52 | 22 | 4 | 47 | 8900.0 | 0.8227 |
| `grover_3q_101` | `microsoft_majorana_1` | `topological` | 3 | 86 -> 53 | 165 | 22 | 4 | 103 | 13300.0 | 0.9993 |
| `grover_3q_101` | `dwave_advantage_system4_1` | `quantum_annealing` | 3 | 86 -> 53 | 29 | 17 | 0 | 34 | 2668.0 | 0.9298 |
| `bv_5q_s1011` | `ibm_fez` | `superconducting_transmon` | 5 | 19 -> 15 | 8 | 3 | 0 | 6 | 1508.0 | 0.9501 |
| `bv_5q_s1011` | `rigetti_ankaa_3` | `superconducting_transmon` | 5 | 19 -> 15 | 8 | 3 | 0 | 6 | 1296.0 | 0.8794 |
| `bv_5q_s1011` | `ionq_forte_1` | `trapped_ion` | 5 | 19 -> 15 | 14 | 3 | 0 | 8 | 2640000.0 | 0.9760 |
| `bv_5q_s1011` | `quantinuum_h2_1` | `trapped_ion` | 5 | 19 -> 15 | 8 | 3 | 0 | 6 | 950000.0 | 0.9917 |
| `bv_5q_s1011` | `quera_gemini` | `neutral_atom` | 5 | 19 -> 15 | 8 | 3 | 0 | 6 | 4500.0 | 0.9349 |
| `bv_5q_s1011` | `quandela_belenos` | `photonic` | 5 | 19 -> 15 | 11 | 4 | 1 | 10 | 1150.0 | 0.8846 |
| `bv_5q_s1011` | `intel_tunnel_falls` | `silicon_spin` | 5 | 19 -> 15 | 11 | 8 | 1 | 14 | 1570.0 | 0.8847 |
| `bv_5q_s1011` | `qutech_nv_center_5` | `diamond_nv` | 5 | 19 -> 15 | 8 | 3 | 0 | 6 | 2360.0 | 0.8831 |
| `bv_5q_s1011` | `alicebob_emu_6q_physical` | `superconducting_cat` | 5 | 19 -> 15 | 9 | 4 | 1 | 9 | 2400.0 | 0.9310 |
| `bv_5q_s1011` | `microsoft_majorana_1` | `topological` | 5 | 19 -> 15 | 10 | 3 | 0 | 7 | 1900.0 | 0.9996 |
| `bv_5q_s1011` | `dwave_advantage_system4_1` | `quantum_annealing` | 5 | 19 -> 15 | 8 | 3 | 0 | 6 | 1268.0 | 0.9490 |
| `qft_4q_roundtrip` | `ibm_fez` | `superconducting_transmon` | 4 | 30 -> 6 | 2 | 0 | 0 | 2 | 1272.0 | 0.9562 |
| `qft_4q_roundtrip` | `rigetti_ankaa_3` | `superconducting_transmon` | 4 | 30 -> 6 | 2 | 0 | 0 | 2 | 1040.0 | 0.9113 |
| `qft_4q_roundtrip` | `ionq_forte_1` | `trapped_ion` | 4 | 30 -> 6 | 2 | 0 | 0 | 2 | 435000.0 | 0.9837 |
| `qft_4q_roundtrip` | `quantinuum_h2_1` | `trapped_ion` | 4 | 30 -> 6 | 2 | 0 | 0 | 2 | 175000.0 | 0.9952 |
| `qft_4q_roundtrip` | `quera_gemini` | `neutral_atom` | 4 | 30 -> 6 | 2 | 0 | 0 | 2 | 2000.0 | 0.9517 |
| `qft_4q_roundtrip` | `quandela_belenos` | `photonic` | 4 | 30 -> 6 | 2 | 0 | 0 | 2 | 1010.0 | 0.9209 |
| `qft_4q_roundtrip` | `intel_tunnel_falls` | `silicon_spin` | 4 | 30 -> 6 | 2 | 0 | 0 | 2 | 1050.0 | 0.9281 |
| `qft_4q_roundtrip` | `qutech_nv_center_5` | `diamond_nv` | 4 | 30 -> 6 | 2 | 0 | 0 | 2 | 1080.0 | 0.9028 |
| `qft_4q_roundtrip` | `alicebob_emu_6q_physical` | `superconducting_cat` | 4 | 30 -> 6 | 2 | 0 | 0 | 2 | 1100.0 | 0.9580 |
| `qft_4q_roundtrip` | `microsoft_majorana_1` | `topological` | 4 | 30 -> 6 | 2 | 0 | 0 | 2 | 1100.0 | 0.9996 |
| `qft_4q_roundtrip` | `dwave_advantage_system4_1` | `quantum_annealing` | 4 | 30 -> 6 | 2 | 0 | 0 | 2 | 1032.0 | 0.9561 |
| `tfim_4q_trotter` | `ibm_fez` | `superconducting_transmon` | 4 | 22 -> 22 | 20 | 6 | 0 | 11 | 1740.0 | 0.9429 |
| `tfim_4q_trotter` | `rigetti_ankaa_3` | `superconducting_transmon` | 4 | 22 -> 22 | 28 | 12 | 0 | 28 | 2400.0 | 0.7936 |
| `tfim_4q_trotter` | `ionq_forte_1` | `trapped_ion` | 4 | 22 -> 22 | 28 | 6 | 0 | 13 | 4245000.0 | 0.9683 |
| `tfim_4q_trotter` | `quantinuum_h2_1` | `trapped_ion` | 4 | 22 -> 22 | 12 | 6 | 0 | 9 | 1475000.0 | 0.9883 |
| `tfim_4q_trotter` | `quera_gemini` | `neutral_atom` | 4 | 22 -> 22 | 24 | 12 | 0 | 23 | 18000.0 | 0.8927 |
| `tfim_4q_trotter` | `quandela_belenos` | `photonic` | 4 | 22 -> 22 | 28 | 12 | 0 | 28 | 1420.0 | 0.8147 |
| `tfim_4q_trotter` | `intel_tunnel_falls` | `silicon_spin` | 4 | 22 -> 22 | 28 | 24 | 0 | 38 | 2650.0 | 0.8022 |
| `tfim_4q_trotter` | `qutech_nv_center_5` | `diamond_nv` | 4 | 22 -> 22 | 30 | 15 | 1 | 33 | 8360.0 | 0.8088 |
| `tfim_4q_trotter` | `alicebob_emu_6q_physical` | `superconducting_cat` | 4 | 22 -> 22 | 16 | 12 | 0 | 22 | 4600.0 | 0.8866 |
| `tfim_4q_trotter` | `microsoft_majorana_1` | `topological` | 4 | 22 -> 22 | 54 | 12 | 0 | 49 | 6800.0 | 0.9994 |
| `tfim_4q_trotter` | `dwave_advantage_system4_1` | `quantum_annealing` | 4 | 22 -> 22 | 12 | 6 | 0 | 9 | 1436.0 | 0.9434 |
| `complex_teleported_grover_6q` | `ibm_fez` | `superconducting_transmon` | 6 | 169 -> 99 | 89 | 35 | 0 | 100 | 5596.0 | 0.8660 |
| `complex_teleported_grover_6q` | `rigetti_ankaa_3` | `superconducting_transmon` | 6 | 169 -> 99 | 90 | 37 | 2 | 104 | 6272.0 | 0.5562 |
| `complex_teleported_grover_6q` | `ionq_forte_1` | `trapped_ion` | 6 | 169 -> 99 | 99 | 37 | 0 | 106 | 31215000.0 | 0.8882 |
| `complex_teleported_grover_6q` | `quantinuum_h2_1` | `trapped_ion` | 6 | 169 -> 99 | 57 | 35 | 0 | 69 | 9275000.0 | 0.9508 |
| `complex_teleported_grover_6q` | `quera_gemini` | `neutral_atom` | 6 | 169 -> 99 | 62 | 35 | 0 | 71 | 54500.0 | 0.7721 |
| `complex_teleported_grover_6q` | `quandela_belenos` | `photonic` | 6 | 169 -> 99 | 121 | 53 | 12 | 117 | 2925.0 | 0.5185 |
| `complex_teleported_grover_6q` | `intel_tunnel_falls` | `silicon_spin` | 6 | 169 -> 99 | 121 | 102 | 12 | 164 | 8170.0 | 0.4896 |
| `complex_teleported_grover_6q` | `alicebob_emu_6q_physical` | `superconducting_cat` | 6 | 169 -> 99 | 88 | 53 | 12 | 95 | 18200.0 | 0.6577 |
| `complex_teleported_grover_6q` | `microsoft_majorana_1` | `topological` | 6 | 169 -> 99 | 112 | 35 | 0 | 101 | 14300.0 | 0.9989 |
| `complex_teleported_grover_6q` | `dwave_advantage_system4_1` | `quantum_annealing` | 6 | 169 -> 99 | 54 | 37 | 0 | 70 | 4504.0 | 0.8622 |

## 4. Live 63-Task AWS Braket Benchmark Matrix (`7 Circuits × 9 Targets`)

Executed in parallel via `tests/test_braket_63_matrix.py` (`pytest tests/test_braket_63_matrix.py -v`) on AWS account `111120148237` across all 9 active AWS Braket targets (`sv1`, `dm1`, `iqm_garnet`, `iqm_emerald`, `rigetti_cepheus_1_108q`, `ionq_forte_1`, `ionq_forte_enterprise_1`, `aqt_ibex_q1`, `quera_aquila`). Full task receipts, S3 locations, and canonical big-endian histograms are saved in `artifacts/aws_braket_runs/live_braket_63_matrix.json`.

- **Total Live Tasks**: `63` (`0 FAILED`, `0 CANCELLED`)
- **Completed (`23/63`)**:
  - `7/7` on **`sv1`** (`arn:aws:braket:::device/quantum-simulator/amazon/sv1`, `1000` shots)
  - `7/7` on **`dm1`** (`arn:aws:braket:::device/quantum-simulator/amazon/dm1`, `1000` shots)
  - `7/7` on **`rigetti_cepheus_1_108q`** (`arn:aws:braket:us-west-1::device/qpu/rigetti/Cepheus-1-108Q`, `100` shots — live 108-qubit superconducting QPU)
  - `2/7` on **`quera_aquila`** (`arn:aws:braket:us-east-1::device/qpu/quera/Aquila`, `100` shots — live 256-atom neutral-atom QPU, with the remaining `5/7` at queue positions `#1..#5`)
- **Queued on Live QPU Hardware (`40/63`)**:
  - `5/7` on **`quera_aquila`** (`us-east-1`, queue positions `#1..#5`)
  - `7/7` on **`iqm_garnet`** (`eu-north-1`, queue positions `#9..#15`)
  - `7/7` on **`iqm_emerald`** (`eu-north-1`, queue positions `#4..#10`)
  - `7/7` on **`ionq_forte_1`** (`us-east-1`, queue positions `#10..#16`)
  - `7/7` on **`ionq_forte_enterprise_1`** (`us-east-1`, queue positions `#3..#9`)
  - `7/7` on **`aqt_ibex_q1`** (`eu-north-1`, queue positions `>2000`)

| # | Target | Region | Circuit | Q | Shots | Status | Top Measured Bitstrings (Big-Endian) / Queue Position | Quantum Task ARN |
| :---: | :--- | :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| 1 | `sv1` | `us-east-1` | `bell_2q.fyn` | 2 | 1000 | **COMPLETED** | `11`: 502/1000 (50.2%), `00`: 498/1000 (49.8%) | `arn:aws:braket:us-east-1:111120148237:quantum-task/28e2acb8-a2be-4ae1-87c1-a4d6b35ef691` |
| 2 | `sv1` | `us-east-1` | `grover_3q_101.fyn` | 3 | 1000 | **COMPLETED** | `101`: 939/1000 (93.9%), `000`: 14/1000 (1.4%) | `arn:aws:braket:us-east-1:111120148237:quantum-task/fdd0dbc0-f4ac-41c8-b594-d84171e7650b` |
| 3 | `sv1` | `us-east-1` | `qft_4q_roundtrip.fyn` | 4 | 1000 | **COMPLETED** | `0101`: 1000/1000 (100.0%) | `arn:aws:braket:us-east-1:111120148237:quantum-task/f0079ab5-fcc0-4fec-937c-91df5fe4ee6f` |
| 4 | `sv1` | `us-east-1` | `tfim_4q_trotter.fyn` | 4 | 1000 | **COMPLETED** | `0000`: 253/1000 (25.3%), `1111`: 246/1000 (24.6%) | `arn:aws:braket:us-east-1:111120148237:quantum-task/5b97ac7c-291f-46ef-b04b-5d5b2f887afb` |
| 5 | `sv1` | `us-east-1` | `bv_5q_s1011.fyn` | 5 | 1000 | **COMPLETED** | `1011`: 1000/1000 (100.0%) | `arn:aws:braket:us-east-1:111120148237:quantum-task/2be962ea-a5ea-4dd4-9c7d-da734dbf35f9` |
| 6 | `sv1` | `us-east-1` | `complex_teleported_grover_6q.fyn` | 6 | 1000 | **COMPLETED** | `011010`: 255/1000 (25.5%), `101010`: 241/1000 (24.1%) (`c[2..4]="101"`: 94.7%) | `arn:aws:braket:us-east-1:111120148237:quantum-task/70d6665b-770f-45ab-86d3-fc6a14b072d8` |
| 7 | `sv1` | `us-east-1` | `ghz_8q.fyn` | 8 | 1000 | **COMPLETED** | `00000000`: 516/1000 (51.6%), `11111111`: 484/1000 (48.4%) | `arn:aws:braket:us-east-1:111120148237:quantum-task/41d50767-4be2-49d2-a12a-afc8cff83212` |
| 8 | `dm1` | `us-east-1` | `bell_2q.fyn` | 2 | 1000 | **COMPLETED** | `11`: 508/1000 (50.8%), `00`: 492/1000 (49.2%) | `arn:aws:braket:us-east-1:111120148237:quantum-task/62d384ef-8b99-4a62-86f3-65b53a43360a` |
| 9 | `dm1` | `us-east-1` | `grover_3q_101.fyn` | 3 | 1000 | **COMPLETED** | `101`: 951/1000 (95.1%), `000`: 9/1000 (0.9%) | `arn:aws:braket:us-east-1:111120148237:quantum-task/4c883584-4619-4867-8f16-1aff94f6e076` |
| 10 | `dm1` | `us-east-1` | `qft_4q_roundtrip.fyn` | 4 | 1000 | **COMPLETED** | `0101`: 1000/1000 (100.0%) | `arn:aws:braket:us-east-1:111120148237:quantum-task/9f4652b1-1546-4836-8c55-f8ccc9b2313c` |
| 11 | `dm1` | `us-east-1` | `tfim_4q_trotter.fyn` | 4 | 1000 | **COMPLETED** | `0000`: 270/1000 (27.0%), `1111`: 262/1000 (26.2%) | `arn:aws:braket:us-east-1:111120148237:quantum-task/d9b41445-ea88-4665-b495-9a5b220c659e` |
| 12 | `dm1` | `us-east-1` | `bv_5q_s1011.fyn` | 5 | 1000 | **COMPLETED** | `1011`: 1000/1000 (100.0%) | `arn:aws:braket:us-east-1:111120148237:quantum-task/7de5645c-8a9e-4010-99e8-2a3a6c14ad62` |
| 13 | `dm1` | `us-east-1` | `complex_teleported_grover_6q.fyn` | 6 | 1000 | **COMPLETED** | `111010`: 243/1000 (24.3%), `101010`: 236/1000 (23.6%) (`c[2..4]="101"`: 94.3%) | `arn:aws:braket:us-east-1:111120148237:quantum-task/efcb4d97-cd79-480a-8b34-96a428f55a65` |
| 14 | `dm1` | `us-east-1` | `ghz_8q.fyn` | 8 | 1000 | **COMPLETED** | `00000000`: 512/1000 (51.2%), `11111111`: 488/1000 (48.8%) | `arn:aws:braket:us-east-1:111120148237:quantum-task/b055cc4f-844c-4c10-9d93-e9f0c294f910` |
| 15 | `iqm_garnet` | `eu-north-1` | `bell_2q.fyn` | 2 | 100 | **QUEUED** | Queue #9 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:eu-north-1:111120148237:quantum-task/d53550e6-bd5b-4213-8260-82ac5510893b` |
| 16 | `iqm_garnet` | `eu-north-1` | `grover_3q_101.fyn` | 3 | 100 | **QUEUED** | Queue #10 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:eu-north-1:111120148237:quantum-task/bc07fd36-ca34-47e5-aa37-5929283b1329` |
| 17 | `iqm_garnet` | `eu-north-1` | `qft_4q_roundtrip.fyn` | 4 | 100 | **QUEUED** | Queue #12 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:eu-north-1:111120148237:quantum-task/080ab0a4-540b-4ee9-9f41-3c551ec79db2` |
| 18 | `iqm_garnet` | `eu-north-1` | `tfim_4q_trotter.fyn` | 4 | 100 | **QUEUED** | Queue #11 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:eu-north-1:111120148237:quantum-task/30c6b0d0-754a-4110-b744-f90893a83cd4` |
| 19 | `iqm_garnet` | `eu-north-1` | `bv_5q_s1011.fyn` | 5 | 100 | **QUEUED** | Queue #15 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:eu-north-1:111120148237:quantum-task/cfa7d8e5-6f5c-4e39-96d5-33da8c1e55e1` |
| 20 | `iqm_garnet` | `eu-north-1` | `complex_teleported_grover_6q.fyn` | 6 | 100 | **QUEUED** | Queue #13 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:eu-north-1:111120148237:quantum-task/c285a8e0-e0cc-4ff8-ba7b-743c7d7a762f` |
| 21 | `iqm_garnet` | `eu-north-1` | `ghz_8q.fyn` | 8 | 100 | **QUEUED** | Queue #14 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:eu-north-1:111120148237:quantum-task/8e896c2f-299a-44cc-b977-fb2b36799f72` |
| 22 | `iqm_emerald` | `eu-north-1` | `bell_2q.fyn` | 2 | 100 | **QUEUED** | Queue #4 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:eu-north-1:111120148237:quantum-task/b92c2e88-56e2-4c0a-ae7b-f9d1f4519d52` |
| 23 | `iqm_emerald` | `eu-north-1` | `grover_3q_101.fyn` | 3 | 100 | **QUEUED** | Queue #7 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:eu-north-1:111120148237:quantum-task/c2e0b249-ef0c-4817-bfc7-3f128ad19d56` |
| 24 | `iqm_emerald` | `eu-north-1` | `qft_4q_roundtrip.fyn` | 4 | 100 | **QUEUED** | Queue #10 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:eu-north-1:111120148237:quantum-task/9350810c-1333-420b-96f4-2ca1128d3070` |
| 25 | `iqm_emerald` | `eu-north-1` | `tfim_4q_trotter.fyn` | 4 | 100 | **QUEUED** | Queue #6 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:eu-north-1:111120148237:quantum-task/944f4fe1-d3b7-4848-9b85-bcfc9e165ad6` |
| 26 | `iqm_emerald` | `eu-north-1` | `bv_5q_s1011.fyn` | 5 | 100 | **QUEUED** | Queue #8 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:eu-north-1:111120148237:quantum-task/7a977e74-0ebf-4ee4-93ad-91bdec6f0c50` |
| 27 | `iqm_emerald` | `eu-north-1` | `complex_teleported_grover_6q.fyn` | 6 | 100 | **QUEUED** | Queue #5 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:eu-north-1:111120148237:quantum-task/590ea198-4376-4dde-b2db-94617ee6190f` |
| 28 | `iqm_emerald` | `eu-north-1` | `ghz_8q.fyn` | 8 | 100 | **QUEUED** | Queue #9 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:eu-north-1:111120148237:quantum-task/6050b914-fab9-425a-803a-8647c7db8d2a` |
| 29 | `rigetti_cepheus_1_108q` | `us-west-1` | `bell_2q.fyn` | 2 | 100 | **COMPLETED** | `11`: 44/100 (44.0%), `00`: 43/100 (43.0%) | `arn:aws:braket:us-west-1:111120148237:quantum-task/d22dbdc3-1af7-40e1-bc63-a2408eb44300` |
| 30 | `rigetti_cepheus_1_108q` | `us-west-1` | `grover_3q_101.fyn` | 3 | 100 | **COMPLETED** | `111`: 18/100 (18.0%), `011`: 16/100 (16.0%) | `arn:aws:braket:us-west-1:111120148237:quantum-task/646dfc56-7e82-4b39-8c71-14d837fc95a4` |
| 31 | `rigetti_cepheus_1_108q` | `us-west-1` | `qft_4q_roundtrip.fyn` | 4 | 100 | **COMPLETED** | `0101`: 72/100 (72.0%), `0111`: 13/100 (13.0%) | `arn:aws:braket:us-west-1:111120148237:quantum-task/7cec1188-211d-4a6f-b8c0-0686a75336f5` |
| 32 | `rigetti_cepheus_1_108q` | `us-west-1` | `tfim_4q_trotter.fyn` | 4 | 100 | **COMPLETED** | `0011`: 18/100 (18.0%), `1111`: 15/100 (15.0%) | `arn:aws:braket:us-west-1:111120148237:quantum-task/4c61dac3-df84-4f4a-bd47-8d786edbea6d` |
| 33 | `rigetti_cepheus_1_108q` | `us-west-1` | `bv_5q_s1011.fyn` | 5 | 100 | **COMPLETED** | `1001`: 44/100 (44.0%), `1000`: 14/100 (14.0%), `1011`: 13/100 (13.0%) | `arn:aws:braket:us-west-1:111120148237:quantum-task/816872c1-7d38-41f9-a407-f5ac876f8af8` |
| 34 | `rigetti_cepheus_1_108q` | `us-west-1` | `complex_teleported_grover_6q.fyn` | 6 | 100 | **COMPLETED** | `010010`: 6/100 (6.0%), `010011`: 6/100 (6.0%) | `arn:aws:braket:us-west-1:111120148237:quantum-task/609a8310-0158-4c34-99d6-3ca611c81fcf` |
| 35 | `rigetti_cepheus_1_108q` | `us-west-1` | `ghz_8q.fyn` | 8 | 100 | **COMPLETED** | `00000000`: 16/100 (16.0%), `01000000`: 7/100 (7.0%) | `arn:aws:braket:us-west-1:111120148237:quantum-task/25fea5ce-64d8-46ef-b487-790f83b2b06f` |
| 36 | `ionq_forte_1` | `us-east-1` | `bell_2q.fyn` | 2 | 100 | **QUEUED** | Queue #11 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:us-east-1:111120148237:quantum-task/e410ed1d-cbe3-40e5-8254-25d852637342` |
| 37 | `ionq_forte_1` | `us-east-1` | `grover_3q_101.fyn` | 3 | 100 | **QUEUED** | Queue #12 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:us-east-1:111120148237:quantum-task/65bdc9e5-d055-4e24-9a77-0c175c266726` |
| 38 | `ionq_forte_1` | `us-east-1` | `qft_4q_roundtrip.fyn` | 4 | 100 | **QUEUED** | Queue #14 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:us-east-1:111120148237:quantum-task/4bea9a4f-bbdd-4f12-9c3d-4a7b69a95c23` |
| 39 | `ionq_forte_1` | `us-east-1` | `tfim_4q_trotter.fyn` | 4 | 100 | **QUEUED** | Queue #10 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:us-east-1:111120148237:quantum-task/75b7ef93-3250-40d6-8a91-70594a3bbbfd` |
| 40 | `ionq_forte_1` | `us-east-1` | `bv_5q_s1011.fyn` | 5 | 100 | **QUEUED** | Queue #13 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:us-east-1:111120148237:quantum-task/0e69895b-fe91-46db-a008-f09344e1bbc9` |
| 41 | `ionq_forte_1` | `us-east-1` | `complex_teleported_grover_6q.fyn` | 6 | 100 | **QUEUED** | Queue #16 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:us-east-1:111120148237:quantum-task/3facccd7-c105-4669-93b5-a290606fe1c9` |
| 42 | `ionq_forte_1` | `us-east-1` | `ghz_8q.fyn` | 8 | 100 | **QUEUED** | Queue #15 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:us-east-1:111120148237:quantum-task/6969c0da-8a9c-48e3-8f2a-f5be0e5311a2` |
| 43 | `ionq_forte_enterprise_1` | `us-east-1` | `bell_2q.fyn` | 2 | 100 | **QUEUED** | Queue #5 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:us-east-1:111120148237:quantum-task/dca72173-8f91-49a5-82c9-a221e58f9380` |
| 44 | `ionq_forte_enterprise_1` | `us-east-1` | `grover_3q_101.fyn` | 3 | 100 | **QUEUED** | Queue #4 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:us-east-1:111120148237:quantum-task/05edf364-c7d7-473d-9da1-14cca00095a3` |
| 45 | `ionq_forte_enterprise_1` | `us-east-1` | `qft_4q_roundtrip.fyn` | 4 | 100 | **QUEUED** | Queue #9 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:us-east-1:111120148237:quantum-task/ab06e454-fef7-44d2-a0d7-e19b2632645c` |
| 46 | `ionq_forte_enterprise_1` | `us-east-1` | `tfim_4q_trotter.fyn` | 4 | 100 | **QUEUED** | Queue #3 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:us-east-1:111120148237:quantum-task/d1450a75-c0b9-48f7-a18f-47711cd70249` |
| 47 | `ionq_forte_enterprise_1` | `us-east-1` | `bv_5q_s1011.fyn` | 5 | 100 | **QUEUED** | Queue #6 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:us-east-1:111120148237:quantum-task/0f44e87a-3906-4650-9b91-fc5bb6a796fa` |
| 48 | `ionq_forte_enterprise_1` | `us-east-1` | `complex_teleported_grover_6q.fyn` | 6 | 100 | **QUEUED** | Queue #8 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:us-east-1:111120148237:quantum-task/14c19dfc-5148-402f-9cef-af96bef77532` |
| 49 | `ionq_forte_enterprise_1` | `us-east-1` | `ghz_8q.fyn` | 8 | 100 | **QUEUED** | Queue #7 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:us-east-1:111120148237:quantum-task/c21bff71-5b37-4a8b-aba6-2a46b3b3b186` |
| 50 | `aqt_ibex_q1` | `eu-north-1` | `bell_2q.fyn` | 2 | 100 | **QUEUED** | Queue >2000 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:eu-north-1:111120148237:quantum-task/bee3aa8a-33d9-46b6-896b-81bf4e81bf83` |
| 51 | `aqt_ibex_q1` | `eu-north-1` | `grover_3q_101.fyn` | 3 | 100 | **QUEUED** | Queue >2000 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:eu-north-1:111120148237:quantum-task/970d708b-626e-4e31-90f7-5f2be54712af` |
| 52 | `aqt_ibex_q1` | `eu-north-1` | `qft_4q_roundtrip.fyn` | 4 | 100 | **QUEUED** | Queue >2000 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:eu-north-1:111120148237:quantum-task/de2edfcb-849d-4c55-a8df-41b96fbbd167` |
| 53 | `aqt_ibex_q1` | `eu-north-1` | `tfim_4q_trotter.fyn` | 4 | 100 | **QUEUED** | Queue >2000 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:eu-north-1:111120148237:quantum-task/3f908489-1ff2-4190-8aac-c30594b6789c` |
| 54 | `aqt_ibex_q1` | `eu-north-1` | `bv_5q_s1011.fyn` | 5 | 100 | **QUEUED** | Queue >2000 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:eu-north-1:111120148237:quantum-task/65770786-2900-4c99-aa2a-fdd94971aa16` |
| 55 | `aqt_ibex_q1` | `eu-north-1` | `complex_teleported_grover_6q.fyn` | 6 | 100 | **QUEUED** | Queue >2000 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:eu-north-1:111120148237:quantum-task/d46fdcda-c598-4bf3-9ad8-809686117865` |
| 56 | `aqt_ibex_q1` | `eu-north-1` | `ghz_8q.fyn` | 8 | 100 | **QUEUED** | Queue >2000 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:eu-north-1:111120148237:quantum-task/a19bbb8c-0aff-461a-8b38-07a8e7eae271` |
| 57 | `quera_aquila` | `us-east-1` | `bell_2q.fyn` | 2 | 100 | **QUEUED** | Queue #1 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:us-east-1:111120148237:quantum-task/04e338ad-a9b0-4871-a319-119f6aec918b` |
| 58 | `quera_aquila` | `us-east-1` | `grover_3q_101.fyn` | 3 | 100 | **COMPLETED** | `100`: 45/100 (45.0%), `010`: 31/100 (31.0%), `001`: 17/100 (17.0%) | `arn:aws:braket:us-east-1:111120148237:quantum-task/f5f57495-7ce4-4991-be44-a775907d4e5d` |
| 59 | `quera_aquila` | `us-east-1` | `qft_4q_roundtrip.fyn` | 4 | 100 | **QUEUED** | Queue #4 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:us-east-1:111120148237:quantum-task/0528da33-a1f4-4ff0-b9c1-ac02a3e74c2e` |
| 60 | `quera_aquila` | `us-east-1` | `tfim_4q_trotter.fyn` | 4 | 100 | **COMPLETED** | `1001`: 72/100 (72.0%), `1010`: 9/100 (9.0%), `0101`: 7/100 (7.0%) | `arn:aws:braket:us-east-1:111120148237:quantum-task/9bdbfd1f-0e21-4611-9feb-ac087f79962f` |
| 61 | `quera_aquila` | `us-east-1` | `bv_5q_s1011.fyn` | 5 | 100 | **QUEUED** | Queue #5 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:us-east-1:111120148237:quantum-task/25bd0e33-d388-4d60-b45f-168199876ce6` |
| 62 | `quera_aquila` | `us-east-1` | `complex_teleported_grover_6q.fyn` | 6 | 100 | **QUEUED** | Queue #3 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:us-east-1:111120148237:quantum-task/27e3db90-8dc5-4411-a967-3d84846ac549` |
| 63 | `quera_aquila` | `us-east-1` | `ghz_8q.fyn` | 8 | 100 | **QUEUED** | Queue #2 (`QUANTUM_TASKS_QUEUE`) | `arn:aws:braket:us-east-1:111120148237:quantum-task/bf76d7e1-b306-42e7-9208-8c6faddbfe8c` |

