"""Standard Amazon Braket SDK (Non-Verbatim Logical OpenQASM 3.0) 49-Task Baseline & Live Rigetti Head-to-Head Runner.

This module implements all 7 canonical benchmark algorithms the way a regular
quantum developer writes them in the Amazon Braket SDK (standard logical
OpenQASM 3.0 without `#pragma braket verbatim` and without hardware-specific
qubit/pulse compilation), builds the 49-combination real-hardware matrix
(7 circuits x 7 real QPUs), and executes a live head-to-head real-hardware
comparison on Rigetti Cepheus-1-108Q against the Fixed Live-Calibrated
Feynman-Bohr-Maxwell (`-O3`) compiler.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import boto3

from fbm import compile_source_to_maxwell
from maxwell_submit import check_gate
from maxwell_submit.adapters import BraketAdapter

REAL_QPU_TARGETS: list[dict[str, Any]] = [
    {
        "target_id": "rigetti_cepheus_1_108q",
        "chip_id": "rigetti_cepheus_1",
        "device_arn": "arn:aws:braket:us-west-1::device/qpu/rigetti/Cepheus-1-108Q",
        "region": "us-west-1",
        "modality": "superconducting_transmon",
    },
    {
        "target_id": "iqm_garnet",
        "chip_id": "iqm_garnet",
        "device_arn": "arn:aws:braket:eu-north-1::device/qpu/iqm/Garnet",
        "region": "eu-north-1",
        "modality": "superconducting_transmon",
    },
    {
        "target_id": "iqm_emerald",
        "chip_id": "iqm_emerald",
        "device_arn": "arn:aws:braket:eu-north-1::device/qpu/iqm/Emerald",
        "region": "eu-north-1",
        "modality": "superconducting_transmon",
    },
    {
        "target_id": "ionq_forte_1",
        "chip_id": "ionq_forte_enterprise",
        "device_arn": "arn:aws:braket:us-east-1::device/qpu/ionq/Forte-1",
        "region": "us-east-1",
        "modality": "trapped_ion",
    },
    {
        "target_id": "ionq_forte_enterprise_1",
        "chip_id": "ionq_forte_enterprise",
        "device_arn": "arn:aws:braket:us-east-1::device/qpu/ionq/Forte-Enterprise-1",
        "region": "us-east-1",
        "modality": "trapped_ion",
    },
    {
        "target_id": "aqt_ibex_q1",
        "chip_id": "aqt_ibex_q1",
        "device_arn": "arn:aws:braket:eu-north-1::device/qpu/aqt/Ibex-Q1",
        "region": "eu-north-1",
        "modality": "trapped_ion",
    },
    {
        "target_id": "quera_aquila",
        "chip_id": "quera_aquila",
        "device_arn": "arn:aws:braket:us-east-1::device/qpu/quera/Aquila",
        "region": "us-east-1",
        "modality": "neutral_atom",
    },
]

BENCHMARK_CIRCUITS: list[str] = [
    "bell_2q.fyn",
    "grover_3q_101.fyn",
    "qft_4q_roundtrip.fyn",
    "tfim_4q_trotter.fyn",
    "bv_5q_s1011.fyn",
    "complex_teleported_grover_6q.fyn",
    "ghz_8q.fyn",
]


def build_regular_sdk_openqasm3(circuit_name: str) -> tuple[str, int]:
    """Return `(openqasm3_source, num_measured_bits)` as written by a standard Braket SDK user.

    Uses standard logical `qubit[N] q; bit[M] c;` registers and high-level logical gates
    (`h`, `x`, `rx`, `rz`, `cnot`, `cz`, `ccnot`) without `#pragma braket verbatim`,
    delegating qubit placement, routing, and gate decomposition to the vendor's default
    Amazon Braket compiler.
    """
    if circuit_name == "bell_2q.fyn":
        return (
            """OPENQASM 3.0;
qubit[2] q;
bit[2] c;
h q[0];
cnot q[0], q[1];
c[0] = measure q[0];
c[1] = measure q[1];
""",
            2,
        )

    if circuit_name == "grover_3q_101.fyn":
        return (
            """OPENQASM 3.0;
qubit[3] q;
bit[3] c;
h q[0];
h q[1];
h q[2];
// Phase oracle for |101>
x q[1];
h q[2];
ccnot q[0], q[1], q[2];
h q[2];
x q[1];
// Grover diffusion operator
h q[0];
h q[1];
h q[2];
x q[0];
x q[1];
x q[2];
h q[2];
ccnot q[0], q[1], q[2];
h q[2];
x q[0];
x q[1];
x q[2];
h q[0];
h q[1];
h q[2];
c[0] = measure q[0];
c[1] = measure q[1];
c[2] = measure q[2];
""",
            3,
        )

    if circuit_name == "qft_4q_roundtrip.fyn":
        return (
            """OPENQASM 3.0;
qubit[4] q;
bit[4] c;
// Prepare |0101>
x q[1];
x q[3];
// Forward 4-qubit QFT
h q[0];
phaseshift(1.5707963267948966) q[0];
cnot q[1], q[0];
phaseshift(-0.7853981633974483) q[0];
cnot q[1], q[0];
phaseshift(0.7853981633974483) q[1];
cnot q[2], q[0];
phaseshift(-0.39269908169872414) q[0];
cnot q[2], q[0];
cnot q[3], q[0];
phaseshift(-0.19634954084936207) q[0];
cnot q[3], q[0];
h q[1];
cnot q[2], q[1];
phaseshift(-0.7853981633974483) q[1];
cnot q[2], q[1];
cnot q[3], q[1];
phaseshift(-0.39269908169872414) q[1];
cnot q[3], q[1];
h q[2];
cnot q[3], q[2];
phaseshift(-0.7853981633974483) q[2];
cnot q[3], q[2];
h q[3];
// Inverse 4-qubit QFT
h q[3];
cnot q[3], q[2];
phaseshift(0.7853981633974483) q[2];
cnot q[3], q[2];
h q[2];
cnot q[3], q[1];
phaseshift(0.39269908169872414) q[1];
cnot q[3], q[1];
cnot q[2], q[1];
phaseshift(0.7853981633974483) q[1];
cnot q[2], q[1];
h q[1];
cnot q[3], q[0];
phaseshift(0.19634954084936207) q[0];
cnot q[3], q[0];
cnot q[2], q[0];
phaseshift(0.39269908169872414) q[0];
cnot q[2], q[0];
phaseshift(-0.7853981633974483) q[1];
cnot q[1], q[0];
phaseshift(0.7853981633974483) q[0];
cnot q[1], q[0];
phaseshift(-1.5707963267948966) q[0];
h q[0];
c[0] = measure q[0];
c[1] = measure q[1];
c[2] = measure q[2];
c[3] = measure q[3];
""",
            4,
        )

    if circuit_name == "tfim_4q_trotter.fyn":
        return (
            """OPENQASM 3.0;
qubit[4] q;
bit[4] c;
h q[0];
h q[1];
h q[2];
h q[3];
// Trotter step 1
cnot q[0], q[1];
rz(0.7) q[1];
cnot q[0], q[1];
cnot q[1], q[2];
rz(0.7) q[2];
cnot q[1], q[2];
cnot q[2], q[3];
rz(0.7) q[3];
cnot q[2], q[3];
rx(0.5) q[0];
rx(0.5) q[1];
rx(0.5) q[2];
rx(0.5) q[3];
// Trotter step 2
cnot q[0], q[1];
rz(0.7) q[1];
cnot q[0], q[1];
cnot q[1], q[2];
rz(0.7) q[2];
cnot q[1], q[2];
cnot q[2], q[3];
rz(0.7) q[3];
cnot q[2], q[3];
rx(0.5) q[0];
rx(0.5) q[1];
rx(0.5) q[2];
rx(0.5) q[3];
c[0] = measure q[0];
c[1] = measure q[1];
c[2] = measure q[2];
c[3] = measure q[3];
""",
            4,
        )

    if circuit_name == "bv_5q_s1011.fyn":
        return (
            """OPENQASM 3.0;
qubit[5] q;
bit[4] c;
x q[4];
h q[4];
h q[0];
h q[1];
h q[2];
h q[3];
cnot q[0], q[4];
cnot q[2], q[4];
cnot q[3], q[4];
h q[0];
h q[1];
h q[2];
h q[3];
c[0] = measure q[0];
c[1] = measure q[1];
c[2] = measure q[2];
c[3] = measure q[3];
""",
            4,
        )

    if circuit_name == "complex_teleported_grover_6q.fyn":
        return (
            """OPENQASM 3.0;
qubit[6] q;
bit[6] c;
// Prepare initial superposition + Bell pair on q[1], q[2]
h q[0];
h q[3];
h q[4];
h q[1];
cnot q[1], q[2];
// Quantum state teleportation q[0] -> q[2] (deferred measurement form)
cnot q[0], q[1];
h q[0];
cnot q[1], q[2];
cz q[0], q[2];
// 3-qubit Grover on (q[2], q[3], q[4]) for |101>
x q[3];
h q[4];
ccnot q[2], q[3], q[4];
h q[4];
x q[3];
h q[2];
h q[3];
h q[4];
x q[2];
x q[3];
x q[4];
h q[4];
ccnot q[2], q[3], q[4];
h q[4];
x q[2];
x q[3];
x q[4];
h q[2];
h q[3];
h q[4];
// Auxiliary Bell pair + uncompute on q[5]
cnot q[2], q[5];
cnot q[2], q[5];
c[0] = measure q[0];
c[1] = measure q[1];
c[2] = measure q[2];
c[3] = measure q[3];
c[4] = measure q[4];
c[5] = measure q[5];
""",
            6,
        )

    if circuit_name == "ghz_8q.fyn":
        return (
            """OPENQASM 3.0;
qubit[8] q;
bit[8] c;
h q[0];
cnot q[0], q[4];
cnot q[0], q[2];
cnot q[4], q[6];
cnot q[0], q[1];
cnot q[2], q[3];
cnot q[4], q[5];
cnot q[6], q[7];
c[0] = measure q[0];
c[1] = measure q[1];
c[2] = measure q[2];
c[3] = measure q[3];
c[4] = measure q[4];
c[5] = measure q[5];
c[6] = measure q[6];
c[7] = measure q[7];
""",
            8,
        )

    raise ValueError(f"Unknown benchmark circuit: {circuit_name}")


def build_regular_sdk_ahs_program(num_atoms: int) -> dict[str, Any]:
    """Build a standard developer 1D-chain Analog Hamiltonian Simulation payload for QuEra Aquila."""
    spacing = 6.1e-6
    sites = [[round(i * spacing, 9), 0.0] for i in range(num_atoms)]
    return {
        "braketSchemaHeader": {
            "name": "braket.ir.ahs.program",
            "version": "1",
        },
        "setup": {
            "ahs_register": {
                "sites": sites,
                "filling": [1 for _ in range(num_atoms)],
            }
        },
        "hamiltonian": {
            "drivingFields": [
                {
                    "amplitude": {
                        "time_series": {
                            "values": [0.0, 15800000.0, 15800000.0, 0.0],
                            "times": [0.0, 1e-6, 3e-6, 4e-6],
                        },
                        "pattern": "uniform",
                    },
                    "phase": {
                        "time_series": {"values": [0.0, 0.0], "times": [0.0, 4e-6]},
                        "pattern": "uniform",
                    },
                    "detuning": {
                        "time_series": {
                            "values": [-30000000.0, -30000000.0, 30000000.0, 30000000.0],
                            "times": [0.0, 1e-6, 3e-6, 4e-6],
                        },
                        "pattern": "uniform",
                    },
                }
            ],
            "localDetuning": [],
        },
    }


def build_regular_sdk_49_matrix() -> list[dict[str, Any]]:
    """Build all 49 combinations (7 benchmark algorithms x 7 real hardware QPUs) for the Regular SDK baseline."""
    matrix: list[dict[str, Any]] = []
    for target in REAL_QPU_TARGETS:
        for circuit_name in BENCHMARK_CIRCUITS:
            qasm_src, num_clbits = build_regular_sdk_openqasm3(circuit_name)
            if target["target_id"] == "quera_aquila":
                num_atoms = 5 if circuit_name == "bv_5q_s1011.fyn" else num_clbits
                action = build_regular_sdk_ahs_program(num_atoms)
                dialect = "braket.ir.ahs.program"
            else:
                action = {
                    "braketSchemaHeader": {
                        "name": "braket.ir.openqasm.program",
                        "version": "1",
                    },
                    "source": qasm_src,
                    "inputs": {},
                }
                dialect = "braket.ir.openqasm.program (non-verbatim SDK)"
            matrix.append(
                {
                    "target_id": target["target_id"],
                    "chip_id": target["chip_id"],
                    "device_arn": target["device_arn"],
                    "region": target["region"],
                    "modality": target["modality"],
                    "circuit": circuit_name,
                    "num_clbits": num_clbits,
                    "dialect": dialect,
                    "action": action,
                }
            )
    return matrix


def run_rigetti_head_to_head(shots: int = 100) -> dict[str, Any]:
    """Execute live real-hardware head-to-head comparison on Rigetti Cepheus-1-108Q:

    1. 7 Fixed Live-Calibrated FBM Compiler (`-O3`, `#pragma braket verbatim`) tasks
    2. 7 Regular Amazon Braket SDK (Standard Logical OpenQASM 3.0, Non-Verbatim) tasks
    And compare both against the original uncalibrated FBM run on Rigetti Cepheus-1-108Q.
    """
    device_arn = "arn:aws:braket:us-west-1::device/qpu/rigetti/Cepheus-1-108Q"
    region = "us-west-1"
    session = boto3.Session(region_name=region)
    sts = session.client("sts", region_name=region)
    account_id = str(sts.get_caller_identity()["Account"])
    braket = session.client("braket", region_name=region)
    s3 = session.client("s3", region_name=region)

    adapter = BraketAdapter(
        braket_device="rigetti_cepheus_1_108q",
        wait_timeout_seconds=0.5,
    )
    bucket_name = adapter._discover_or_create_braket_bucket(session, region, account_id)

    # Load previous uncalibrated Rigetti run from live_braket_63_matrix.json
    prev_matrix_path = Path("artifacts/aws_braket_runs/live_braket_63_matrix.json")
    prev_rigetti: dict[str, dict[str, Any]] = {}
    if prev_matrix_path.exists():
        prev_data = json.loads(prev_matrix_path.read_text(encoding="utf-8"))
        for t in prev_data.get("tasks", []):
            if t.get("target") == "rigetti_cepheus_1_108q":
                prev_rigetti[t["circuit"]] = t

    fbm_fixed_tasks: dict[str, dict[str, Any]] = {}
    sdk_regular_tasks: dict[str, dict[str, Any]] = {}

    print(f"Submitting 7 Fixed FBM (-O3) tasks + 7 Regular Braket SDK tasks to {device_arn}...")
    for circuit_name in BENCHMARK_CIRCUITS:
        fyn_path = Path("examples") / circuit_name
        # 1. Fixed FBM Compiler (-O3) with live calibration
        comp_res = compile_source_to_maxwell(
            source=fyn_path,
            target_chip="rigetti_cepheus_1",
            opt_level=3,
            shots=shots,
            check_equivalence=True,
        )
        tmp_dir = Path("artifacts/aws_braket_runs/compiled_rigetti_fixed")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        stem = circuit_name.replace(".fyn", "")
        art_path = tmp_dir / f"{stem}.qasm"
        man_path = tmp_dir / f"{stem}.manifest.json"
        art_path.write_bytes(comp_res.maxwell_result.artifact_text.encode("utf-8"))
        man_path.write_text(
            json.dumps(comp_res.maxwell_result.manifest, indent=2),
            encoding="utf-8",
            newline="\n",
        )
        gate_res = check_gate(man_path, art_path, shots=shots, max_cost_usd=50.0)
        receipt = adapter.submit(gate_res, shots=shots, live=True)
        fbm_fixed_tasks[circuit_name] = {
            "task_arn": receipt.job_id,
            "s3_directory": receipt.metadata["s3_directory"],
            "manifest": comp_res.maxwell_result.manifest,
            "qasm": comp_res.maxwell_result.artifact_text,
            "num_clbits": int(comp_res.maxwell_result.manifest["num_clbits"]),
        }
        print(f"  [FBM-Fixed]   {circuit_name:34s} -> {receipt.job_id}")

        # 2. Regular Amazon Braket SDK (Non-Verbatim Logical OpenQASM 3.0)
        sdk_qasm, num_clbits = build_regular_sdk_openqasm3(circuit_name)
        action_str = json.dumps(
            {
                "braketSchemaHeader": {
                    "name": "braket.ir.openqasm.program",
                    "version": "1",
                },
                "source": sdk_qasm,
                "inputs": {},
            }
        )
        s3_prefix = f"fbm-tasks/sdk_baseline/{circuit_name.replace('.fyn', '')}"
        resp = braket.create_quantum_task(
            action=action_str,
            deviceArn=device_arn,
            outputS3Bucket=bucket_name,
            outputS3KeyPrefix=s3_prefix,
            shots=shots,
        )
        sdk_arn = str(resp["quantumTaskArn"])
        sdk_id = sdk_arn.split("/")[-1]
        sdk_regular_tasks[circuit_name] = {
            "task_arn": sdk_arn,
            "s3_directory": f"{s3_prefix}/{sdk_id}",
            "qasm": sdk_qasm,
            "num_clbits": num_clbits,
        }
        print(f"  [SDK-Regular] {circuit_name:34s} -> {sdk_arn}")

    # Poll all 14 tasks until COMPLETED
    pending = {
        *(("fbm", c) for c in BENCHMARK_CIRCUITS),
        *(("sdk", c) for c in BENCHMARK_CIRCUITS),
    }
    deadline = time.monotonic() + 120.0
    while pending and time.monotonic() < deadline:
        time.sleep(2.0)
        done_now = set()
        for kind, c_name in pending:
            entry = fbm_fixed_tasks[c_name] if kind == "fbm" else sdk_regular_tasks[c_name]
            info = braket.get_quantum_task(quantumTaskArn=entry["task_arn"])
            st = str(info.get("status", "CREATED"))
            entry["status"] = st
            if st in ("COMPLETED", "FAILED", "CANCELLED"):
                if "outputS3Directory" in info:
                    entry["s3_directory"] = str(info["outputS3Directory"])
                if "failureReason" in info:
                    entry["failure_reason"] = str(info["failureReason"])
                done_now.add((kind, c_name))
        pending -= done_now
        if done_now:
            print(f"  Completed {len(done_now)} tasks ({len(pending)} remaining)...")

    # Download S3 results and parse histograms
    comparison_rows: list[dict[str, Any]] = []
    for circuit_name in BENCHMARK_CIRCUITS:
        for _kind, store in (("fbm", fbm_fixed_tasks), ("sdk", sdk_regular_tasks)):
            entry = store[circuit_name]
            if entry.get("status") == "COMPLETED":
                key = f"{entry['s3_directory'].rstrip('/')}/results.json"
                obj = s3.get_object(Bucket=bucket_name, Key=key)
                res_json = json.loads(obj["Body"].read().decode("utf-8"))
                measurements = res_json.get("measurements", [])
                counts: dict[str, int] = {}
                for row in measurements:
                    b_str = "".join(str(int(b)) for b in row[: entry["num_clbits"]])
                    counts[b_str] = counts.get(b_str, 0) + 1
                sorted_counts = dict(
                    sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
                )
                entry["counts"] = sorted_counts
                entry["probabilities"] = {
                    k: round(v / shots, 4) for k, v in sorted_counts.items()
                }
                entry["measured_qubits"] = res_json.get("measuredQubits", [])
                compiled_prog = (
                    res_json.get("additionalMetadata", {})
                    .get("rigettiMetadata", {})
                    .get("compiledProgram", "")
                )
                entry["rigetti_compiled_quil"] = compiled_prog

        old_entry = prev_rigetti.get(circuit_name, {})
        fbm_entry = fbm_fixed_tasks[circuit_name]
        sdk_entry = sdk_regular_tasks[circuit_name]
        comparison_rows.append(
            {
                "circuit": circuit_name,
                "old_uncalibrated_fbm": {
                    "quantum_task_arn": old_entry.get("quantum_task_arn"),
                    "status": old_entry.get("status"),
                    "counts": old_entry.get("counts", {}),
                    "probabilities": old_entry.get("probabilities", {}),
                },
                "regular_braket_sdk": {
                    "quantum_task_arn": sdk_entry["task_arn"],
                    "status": sdk_entry.get("status"),
                    "measured_qubits": sdk_entry.get("measured_qubits", []),
                    "counts": sdk_entry.get("counts", {}),
                    "probabilities": sdk_entry.get("probabilities", {}),
                    "rigetti_compiled_quil": sdk_entry.get("rigetti_compiled_quil", ""),
                },
                "fixed_calibrated_fbm_o3": {
                    "quantum_task_arn": fbm_entry["task_arn"],
                    "status": fbm_entry.get("status"),
                    "final_layout": fbm_entry["manifest"]["final_layout"],
                    "count_2q": fbm_entry["manifest"]["metrics"]["count_2q"],
                    "routed_swaps": fbm_entry["manifest"]["metrics"]["routed_swaps"],
                    "estimated_fidelity": round(
                        float(fbm_entry["manifest"]["estimated_fidelity"]), 4
                    ),
                    "measured_qubits": fbm_entry.get("measured_qubits", []),
                    "counts": fbm_entry.get("counts", {}),
                    "probabilities": fbm_entry.get("probabilities", {}),
                },
            }
        )

    out_dir = Path("artifacts/aws_braket_runs")
    out_dir.mkdir(parents=True, exist_ok=True)

    matrix_49 = build_regular_sdk_49_matrix()
    (out_dir / "sdk_49_matrix_manifest.json").write_text(
        json.dumps(
            {
                "total_combinations": len(matrix_49),
                "num_circuits": len(BENCHMARK_CIRCUITS),
                "num_real_qpus": len(REAL_QPU_TARGETS),
                "combinations": matrix_49,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    report = {
        "device_arn": device_arn,
        "region": region,
        "shots_per_task": shots,
        "total_live_rigetti_tasks_in_comparison": 21,
        "sdk_49_matrix_total_combinations": len(matrix_49),
        "comparisons": comparison_rows,
    }
    report_path = out_dir / "rigetti_compiler_vs_sdk_comparison.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved full comparison report to {report_path}")
    return report


if __name__ == "__main__":
    run_rigetti_head_to_head(shots=100)
