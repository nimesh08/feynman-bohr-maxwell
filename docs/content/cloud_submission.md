# Cloud Submission & Rule-5 Verbatim Execution (`maxwell_submit`)

The `maxwell_submit` package executes compiled Maxwell artifacts across cloud quantum providers, local statevector/noise simulators, and offline VCR-style response cassettes while enforcing strict pre-flight safety, budget limits, and zero downstream transpiler rewiring (**Rule 5**).

## 1. The 7-Point Pre-Flight Safety & Budget Gate (`check_gate`)

Before any live cloud submission is transmitted, `maxwell_submit.gate.check_gate` validates seven mandatory invariants:

1. **Chip Status**: Blocks `offline_only`, `deprecated`, and `roadmap` targets when running in `live` mode.
2. **Chip Identity Match**: Verifies `manifest["chip"] == request.chip`.
3. **Cryptographic Artifact Integrity**: Recomputes `sha256(artifact_bytes)` and verifies it matches `manifest["artifact_sha256"]`, preventing accidental post-compilation tampering.
4. **Verified Topology Guard**: Blocks unverified hardware topologies unless `--allow-unverified-topology` is explicitly set.
5. **Hardware Capacity Limits**: Enforces `total_gates <= chip.max_gates` and `shots <= chip.max_shots`.
6. **Post-Selection Acknowledgement**: Requires `--allow-post-selection` when submitting photonic dual-rail circuits with non-unitary post-selection.
7. **Budget & Cost Guard (`--max-cost-usd`)**: Evaluates the exact vendor pricing formula ($C_{\text{task}} + N_{\text{shots}} C_{\text{shot}} + T_{\text{est}} C_{\text{min}}$ plus Quantinuum HQC credits) and aborts before network transmission if the estimated cost exceeds `max_cost_usd` (default `$5.00`).

## 2. Redacted Credentials (`ApiKey`)

All cloud tokens and secrets are wrapped in `maxwell_submit.credentials.ApiKey`. Its `__repr__`, `__str__`, and `__format__` methods unconditionally return `"<redacted>"`, ensuring API keys can never leak into stack traces, logs, or serialized manifests. Calling `.expose()` is restricted to the final HTTP Authorization header construction inside cloud adapters.

## 3. Rule-5 Zero-Rewiring Verbatim Cloud Adapters

Maxwell has already performed optimal placement, LightSABRE routing, and native Cartan/Euler gate synthesis. To prevent cloud SDKs from re-transpiling or re-routing physical circuits, every `maxwell_submit` adapter enforces **Rule 5 (Verbatim Execution)**:

- **AWS Braket (`braket`)**: Wraps physical OpenQASM 3.0 in `#pragma braket verbatim \n box { ... }` and submits directly via `OpenQasmProgram`.
- **Azure Quantum (`azure`)**: Submits with `input_params={"count": shots, "no-opt": True}` (and `targetCapability="AdaptiveExecution"` for `qir-adaptive`).
- **Google Quantum AI (`google`)**: Submits serialized `cirq-json` physical `GridQubit(r, c)` programs directly to `Engine.run_sweep`.
- **IBM Quantum (`ibm` & `ibm_rest`)**: Submits physical `$p` `qasm3-ibm` programs directly to `SamplerV2` or the IBM Quantum REST API (`IBM-API-Version: 2025-05-01`) without importing or invoking `qiskit.transpile`.
- **AQT Arnica (`aqt`) & Alice & Bob (`alicebob`)**: Submits native `aqt-json` (`R`, `RZ`, `RXX`) and physical `qasm2` payloads directly.

## 4. Canonical Big-Endian Bitstring Histograms

Cloud providers return inconsistent bitstring endianness (`little`-endian in Qiskit/Azure/AQT vs `big`-endian in Braket/Cirq). `maxwell_submit.histogram.canonicalize_counts` converts all provider bitstrings, integer outcomes, and hexadecimal registers into **canonical big-endian bitstrings** $c_0 c_1 \dots c_{B-1}$ where the leftmost character is classical bit `c[0]`.

## 5. Live AWS Braket Execution & Multi-Modality QPU Verification Record

`BraketAdapter` (`maxwell-submit --provider braket --mode live`) executes compiled OpenQASM 3.0 verbatim circuits (`qasm3-braket`) and Analog Hamiltonian Simulation (`ahs-json`) programs directly on AWS Braket via `boto3`:

### Step 1 — Live AWS Braket `SV1` Cloud Simulator (`arn:aws:braket:::device/quantum-simulator/amazon/sv1`, `us-east-1`, `shots=1000`)

| Benchmark | Task ARN | Status | S3 Output Location | Canonical Big-Endian Histogram (`counts` / `probabilities`) |
| :--- | :--- | :--- | :--- | :--- |
| `examples/bell_2q.fyn` | `arn:aws:braket:us-east-1:111120148237:quantum-task/28e2acb8-a2be-4ae1-87c1-a4d6b35ef691` | `COMPLETED` | `s3://amazon-braket-us-east-1-111120148237/fbm-tasks/iqm_garnet/d78db8976c9f/28e2acb8-a2be-4ae1-87c1-a4d6b35ef691` | `{"11": 502, "00": 498}` (`11`: `0.502`, `00`: `0.498`) |
| `examples/grover_3q_101.fyn` | `arn:aws:braket:us-east-1:111120148237:quantum-task/fdd0dbc0-f4ac-41c8-b594-d84171e7650b` | `COMPLETED` | `s3://amazon-braket-us-east-1-111120148237/fbm-tasks/iqm_garnet/4a33f1e2e3a1/fdd0dbc0-f4ac-41c8-b594-d84171e7650b` | `{"101": 939, "000": 14, "110": 11, "100": 10, "010": 9, "111": 9, "001": 4, "011": 4}` (`P(101) = 0.939`, theory `121/128 = 0.9453`) |
| `examples/bv_5q_s1011.fyn` | `arn:aws:braket:us-east-1:111120148237:quantum-task/2be962ea-a5ea-4dd4-9c7d-da734dbf35f9` | `COMPLETED` | `s3://amazon-braket-us-east-1-111120148237/fbm-tasks/iqm_garnet/09510d2acc08/2be962ea-a5ea-4dd4-9c7d-da734dbf35f9` | `{"1011": 1000}` (`P(1011) = 1.000`) |

### Step 2 — Live Real Hardware QPUs Across 3 Physical Modalities (`shots=100`, `--max-cost-usd 15.0`)

| Modality | Device (`target_chip`) | Benchmark | Task ARN | Status / Queue Info | S3 Output Location | Result Histogram (`shots=100`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Neutral-Atom Rydberg** | **QuEra Aquila** (`quera_aquila`, `us-east-1`) | `examples/grover_3q_101.fyn` (3-atom Rydberg blockade `ahs-json`) | `arn:aws:braket:us-east-1:111120148237:quantum-task/f5f57495-7ce4-4991-be44-a775907d4e5d` | `COMPLETED` | `s3://amazon-braket-us-east-1-111120148237/fbm-tasks/quera_aquila/04ef8f1f9779/f5f57495-7ce4-4991-be44-a775907d4e5d` | `{"100": 45, "010": 31, "001": 17, "000": 6, "101": 1}` (`93%` single-excitation Rydberg blockade population) |
| **Superconducting Transmon** | **IQM Garnet** (`iqm_garnet`, `eu-north-1`) | `examples/bell_2q.fyn` (`qasm3-braket` verbatim) | `arn:aws:braket:eu-north-1:111120148237:quantum-task/d53550e6-bd5b-4213-8260-82ac5510893b` | `QUEUED` (`position: 9`, Normal queue; weekday execution window) | `s3://amazon-braket-eu-north-1-111120148237/fbm-tasks/iqm_garnet/d78db8976c9f/d53550e6-bd5b-4213-8260-82ac5510893b` | Accepted by Braket verbatim validator; queued for weekday QPU window |
| **Superconducting Transmon** | **IQM Garnet** (`iqm_garnet`, `eu-north-1`) | `examples/grover_3q_101.fyn` (`qasm3-braket` verbatim) | `arn:aws:braket:eu-north-1:111120148237:quantum-task/bc07fd36-ca34-47e5-aa37-5929283b1329` | `QUEUED` (`position: 10`, Normal queue; weekday execution window) | `s3://amazon-braket-eu-north-1-111120148237/fbm-tasks/iqm_garnet/37c9e29803a5/bc07fd36-ca34-47e5-aa37-5929283b1329` | Accepted by Braket verbatim validator; queued for weekday QPU window |
| **Trapped-Ion** | **AQT IBEX Q1** (`aqt_ibex_q1`, `eu-north-1`) | `examples/bell_2q.fyn` (`qasm3-braket` verbatim) | `arn:aws:braket:eu-north-1:111120148237:quantum-task/bee3aa8a-33d9-46b6-896b-81bf4e81bf83` | `QUEUED` (`position: >2000`, Normal queue; Mon/Tue/Wed/Fri window) | `s3://amazon-braket-eu-north-1-111120148237/fbm-tasks/aqt_ibex_q1/34032e065bf3/bee3aa8a-33d9-46b6-896b-81bf4e81bf83` | Accepted by Braket verbatim validator; queued for Mon/Tue/Wed/Fri QPU window |
| **Trapped-Ion** | **AQT IBEX Q1** (`aqt_ibex_q1`, `eu-north-1`) | `examples/grover_3q_101.fyn` (`qasm3-braket` verbatim) | `arn:aws:braket:eu-north-1:111120148237:quantum-task/970d708b-626e-4e31-90f7-5f2be54712af` | `QUEUED` (`position: >2000`, Normal queue; Mon/Tue/Wed/Fri window) | `s3://amazon-braket-eu-north-1-111120148237/fbm-tasks/aqt_ibex_q1/6e607e18e5c7/970d708b-626e-4e31-90f7-5f2be54712af` | Accepted by Braket verbatim validator; queued for Mon/Tue/Wed/Fri QPU window |

