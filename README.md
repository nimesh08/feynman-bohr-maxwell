# Feynman–Bohr–Maxwell Quantum Compiler Stack

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)

**Feynman–Bohr–Maxwell (`fbm`)** is a modular quantum compiler implemented in Python. It translates a high-level quantum program into an optimized intermediate representation, maps it to a target device's topology and native gates, and emits a physical circuit with a verification manifest. The repository also includes local simulation, cloud submission adapters, tests, and saved execution records.

The central design separates language semantics, circuit optimization, and hardware constraints so that each stage can be inspected and used independently.

## Architecture

```text
Feynman source (.fyn)       OpenQASM / Bohr JSON
         |                         |
         v                         v
   Feynman frontend ---------> Bohr IR + optimizer
                                      |
                                      v
                         Maxwell hardware backend
                                      |
                                      v
                  Physical artifact + SHA-256 manifest
                                      |
                                      v
                 Local simulation / cloud submission
```

| Component | Responsibility | Entry points |
| --- | --- | --- |
| **[Feynman](src/feynman)** | Parse and check the `.fyn` language; lower state preparation, custom operators, controlled/inverse gates, and `compute`/`action` uncomputation into Bohr. | `feynmanc`, Python API |
| **[Bohr](src/bohr)** | Represent circuits as a linear quantum SSA graph; optimize gates through cancellation, rotation merging, commutation, phase-polynomial passes, and one-/two-qubit fusion. Supports `.bhr` text and `.bhr.json`. | `bohrc`, Python API |
| **[Maxwell](src/maxwell)** | Select a layout, route qubits, synthesize native gates, check hardware constraints, and emit physical artifacts. Includes LightSABRE routing and Euler/KAK synthesis. | `maxwellc`, Python API |
| **[Submission layer](src/maxwell_submit)** | Check artifact integrity and submission constraints, simulate locally, replay offline responses, and construct provider requests. | `maxwell-submit`, `fbm submit` |

The unified `fbm` CLI connects these stages. [JSON schemas](schemas) and the `fbm serve` JSON-RPC server provide integration points for other languages and circuit editors.

## Quickstart

Requires **Python 3.11+**. From a terminal with your preferred virtual environment active:

```bash
git clone https://github.com/nimesh08/feynman-bohr-maxwell.git
cd feynman-bohr-maxwell
python -m pip install -e ".[dev]"
```

Start with the [two-qubit Bell example](examples/bell_2q.fyn):

```text
module bell_2q {
    qreg q[2];
    creg c[2];
    h q[0];
    cx q[0], q[1];
    measure q -> c;
}
```

Compile it for the IBM Fez profile, then run the emitted circuit on the **local simulator**. These commands require no cloud account:

```bash
python -c "from pathlib import Path; Path('build').mkdir(exist_ok=True)"
fbm compile examples/bell_2q.fyn --target ibm_fez -O3 --dialect qasm3-ibm -o build/bell.qasm
fbm submit build/bell.manifest.json build/bell.qasm --provider local --shots 1024 --seed 42
```

Compilation writes `build/bell.qasm`, `build/bell.mxw`, and `build/bell.manifest.json`. The ideal Bell distribution is 50% `00` and 50% `11`; the submission result includes counts and probabilities. Selecting a hardware profile here controls compilation, while `--provider local` keeps execution on your machine.

To inspect each compiler stage separately:

```bash
feynmanc lower examples/bell_2q.fyn -o build/bell.bhr
bohrc opt build/bell.bhr -O3 -o build/bell.opt.bhr
maxwellc build/bell.opt.bhr --chip ibm_fez -O3 --emit qasm3-ibm -o build/bell.staged.qasm
```

Other useful commands:

```bash
fbm chips
fbm benchmark --chip ibm_fez --circuit bell_2q.fyn
python -m pytest
fbm serve --mode http --host 127.0.0.1 --port 8080
```

The [examples](examples) also cover GHZ states, Grover search, Bernstein–Vazirani, a QFT round trip, and Trotterized Ising evolution. Use each command's `--help` for its current options.

## Coverage and validation

The [hardware registry](src/maxwell/registry/chips) contains **60 profiles**, covering superconducting, trapped-ion, neutral-atom, photonic, spin, diamond-NV, topological, and annealing targets. Profiles include `live`, `offline_only`, `roadmap`, and `deprecated` statuses. A profile or emitter represents a compilation target; its presence does not establish a completed run on that device.

Maxwell emits OpenQASM, QIR, Cirq JSON, Quil, AHS JSON, Blackbird, and other target formats. The tests exercise language checks, optimization, routing, hardware constraints, and local simulation. Layout-aware unitary equivalence checking is limited to circuits of at most 10 qubits and skips circuits containing resets or classical conditions. Reported **estimated fidelity** is a compiler/model metric, not a measured hardware fidelity.

Cloud support has separate implementation and execution evidence:

| Area | What is included |
| --- | --- |
| Local execution | Ideal/noisy simulation and offline cassette replay. |
| Live submission implementation | AWS Braket and IBM REST adapters implement network submission. |
| Other provider adapters | Azure, Google, IBM Runtime, AQT, and Alice & Bob currently construct payloads and support offline replay/simulation; their live submission methods are not implemented. |
| Saved AWS Braket results | The checked-in [63-task record](artifacts/aws_braket_runs/live_braket_63_matrix.json) contains **35 completed tasks and 28 queued tasks** at the time of the saved snapshot. |

Of those 35 completed tasks, **14 ran on the SV1/DM1 cloud simulators** and **21 ran on QPUs**: seven each on Rigetti Cepheus, IonQ Forte Enterprise, and QuEra Aquila. The QuEra entries are analog AHS experiments; task completion alone does not establish equivalence to the original gate-model algorithm. Queued entries record submissions, not completed measurements. These are historical repository records, not a live report of device availability or queue status.

The [benchmark documentation](docs/content/benchmarks.md) provides circuit definitions and compiler metrics, and the [saved run artifacts](artifacts/aws_braket_runs) provide task-level results and comparisons. For recorded task status, use the JSON record above; the narrative benchmark table reflects an earlier snapshot.

## Explore the implementation

- [Feynman language specification](docs/content/feynman_spec.md)
- [Bohr IR and optimization](docs/content/bohr_spec.md)
- [Maxwell hardware compilation](docs/content/maxwell_spec.md)
- [End-to-end benchmark tests](tests/test_benchmarks_e2e.py)
- [AWS Braket compilation and execution tests](tests/test_braket_63_matrix.py)
- [Contributing guide](CONTRIBUTING.md)

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
