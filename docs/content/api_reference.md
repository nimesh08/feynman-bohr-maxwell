# CLI, Python API & JSON-RPC 2.0 Reference

## 1. Command-Line Tools

The package installs five CLI entrypoints:

### `fbm` — Unified Driver & Server
- `fbm compile <input.fyn> --chip <chip_id> [-O0..-O3] [--emit <dialect>] [-o <output>]`
- `fbm run <input.fyn> --chip <chip_id> [--mode local|cassette|dry_run|live] [--shots <N>]`
- `fbm chips [--modality <mod>] [--vendor <vendor>]`
- `fbm serve [--host 127.0.0.1] [--port 8080]`

### `feynmanc` — Feynman Front-End Compiler
- `feynmanc <input.fyn> [-o <output.bhr>] [--json] [--check-only]`

### `bohrc` — Bohr SSA Optimizer & OpenQASM Importer
- `bohrc <input.bhr|.qasm> [-O0..-O3] [-o <output.bhr|.bhr.json>]`

### `maxwellc` — Maxwell Physical Compiler & Verifier
- `maxwellc <input.bhr|.fyn> --chip <chip_id> [-O0..-O3] [--emit <dialect>] [--verify-equivalence] [-o <output>]`

### `maxwell-submit` — Pre-Flight Gate, Simulator & Cloud Submitter
- `maxwell-submit <artifact> --manifest <manifest.json> [--mode local|cassette|dry_run|live] [--shots 1024] [--max-cost-usd 5.0]`

---

## 2. Python API

```python
from feynman import parse_feynman, check_feynman, lower_feynman
from bohr import optimize_bohr, format_bohr, to_json_dict
from maxwell import compile_to_maxwell, verify_maxwell, emit_dialect, build_manifest, load_chip
from maxwell_submit import submit_maxwell, simulate_program, ApiKey

# 1. Parse, verify (F1-F6), and lower Feynman (.fyn) -> Bohr SSA IR
bohr_prog = lower_feynman(open("examples/bell_2q.fyn").read())

# 2. Run 16-round fixed-point Bohr SSA optimization at -O3
opt_bohr = optimize_bohr(bohr_prog, opt_level=3)

# 3. Compile to physical QPU target (VF2PostLayout + LightSABRE + Cartan/Euler + W1-W9 check)
mxw_prog = compile_to_maxwell(opt_bohr, chip="ibm_fez", opt_level=3, verify_equivalence=True)

# 4. Emit target dialect and cryptographic manifest
artifact = emit_dialect(mxw_prog, dialect="qasm3-ibm")
manifest = build_manifest(mxw_prog, artifact, dialect="qasm3-ibm")

# 5. Simulate locally or replay golden cassette
result = submit_maxwell(artifact, manifest, mode="local", shots=1024, seed=42)
print(result.counts)  # {'00': 512, '11': 512}
```

---

## 3. JSON-RPC 2.0 Server (`fbm serve`)

`fbm serve` exposes a zero-dependency HTTP server accepting `POST /rpc` JSON-RPC 2.0 requests and `GET /health` probes:

| RPC Method | Parameters | Description |
| :--- | :--- | :--- |
| `feynman.check` | `{ "source": "<.fyn>" }` | Runs `F1–F6` static analysis and returns qubit/clbit counts or structured diagnostics. |
| `feynman.lower` | `{ "source": "<.fyn>" }` | Lowers `.fyn` source to `.bhr` text and `.bhr.json` schema object. |
| `bohr.optimize` | `{ "bohr": "<.bhr or dict>", "opt_level": 3 }` | Runs the 16-round fixed-point optimizer and returns optimized `.bhr` & `.bhr.json`. |
| `maxwell.list_chips` | `{ "modality"?: "...", "vendor"?: "..." }` | Lists all registered QPU targets and calibration metadata. |
| `maxwell.compile` | `{ "source": "...", "chip": "ibm_fez", "opt_level": 3, "emit": "mxw" }` | Compiles `.fyn` or `.bhr` to physical dialect + `.manifest.json`. |
| `maxwell.simulate` | `{ "source": "...", "chip": "ibm_fez", "shots": 1024, "noisy": false }` | Compiles and simulates the program, returning canonical big-endian counts. |
| `fbm.compile` | `{ "source": "...", "chip": "ibm_fez", "opt_level": 3, "emit": "qasm3-ibm" }` | Full end-to-end compilation from `.fyn` to target artifact + manifest. |
