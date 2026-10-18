# Quickstart Guide

## Installation

Install the core compiler stack (`feynman`, `bohr`, `maxwell`, `maxwell_submit`, and `fbm`) in editable or standard mode on Python 3.11+:

```bash
pip install -e .
```

To install optional development tools (`pytest`, `ruff`, `mypy`) or documentation builders (`mkdocs-material`):

```bash
pip install -e ".[dev,docs]"
```

## 1. Write a Feynman (`.fyn`) Quantum Program

Create a 3-qubit Grover search program (`grover_3q_101.fyn`) that marks the basis state $|101\rangle$ using automatic Bennett uncomputation (`compute { ... } action { ... }`):

```feynman
module grover_3q_101 {
    qreg q[3];
    creg c[3];

    h q[0..2];

    for step in 0..2 {
        compute {
            x q[1];
        } action {
            ctrl(2) z q[0], q[1], q[2];
        }

        compute {
            h q[0..2];
            x q[0..2];
        } action {
            ctrl(2) z q[0], q[1], q[2];
        }
    }

    measure q[0..2] -> c[0..2];
}
```

## 2. Compile Through the Full Pipeline (`fbm compile`)

Compile `examples/grover_3q_101.fyn` to IBM Heron r2 (`ibm_fez`) at optimization level `-O3`:

```bash
fbm compile examples/grover_3q_101.fyn --chip ibm_fez -O3 -o build/grover_ibm_fez.qasm --emit qasm3-ibm
```

Or run each compiler stage individually:

```bash
# Stage 1: Feynman (.fyn) -> Bohr Linear Quantum SSA (.bhr)
feynmanc examples/grover_3q_101.fyn -o build/grover.bhr

# Stage 2: Optimize Bohr SSA IR at -O3
bohrc build/grover.bhr -O3 -o build/grover.opt.bhr

# Stage 3: Route, synthesize, verify (W1-W9 + unitary equivalence), and emit physical dialect
maxwellc build/grover.opt.bhr --chip quantinuum_h2_1 -O3 --verify-equivalence -o build/grover.mxw
```

## 3. Simulate Locally or Replay Golden Cloud Cassettes

Execute the compiled program on the built-in ideal or hardware-calibrated noisy simulator:

```bash
fbm run examples/grover_3q_101.fyn --chip ibm_fez --mode local --shots 1024
```

Replay deterministic offline cloud cassettes or run the 7-point safety gate before live cloud execution:

```bash
maxwell-submit build/grover_ibm_fez.qasm --manifest build/grover_ibm_fez.manifest.json --mode cassette --shots 1024
```

## 4. Language-Agnostic JSON-RPC 2.0 Server (`fbm serve`)

Start the local HTTP/JSON-RPC 2.0 compiler daemon for integration with JavaScript/TypeScript, Rust, or Go SDKs:

```bash
fbm serve --host 127.0.0.1 --port 8080
```
