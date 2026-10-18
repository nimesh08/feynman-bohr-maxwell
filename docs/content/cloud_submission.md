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
