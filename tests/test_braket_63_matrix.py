"""Parallel 63-Task (7 Benchmark Circuits x 9 AWS Braket Targets) Test Suite & Live Runner."""

from __future__ import annotations

import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pytest

from bohr import optimize_bohr
from feynman import compile_feynman_to_bohr
from maxwell import compile_bohr_to_maxwell
from maxwell_submit.adapters import (
    BraketAdapter,
    _adapt_qpu_verbatim_openqasm,
    _extract_qpu_clbit_phys_map,
    _prepare_sv1_openqasm,
    _resolve_num_clbits,
    resolve_braket_target,
)
from maxwell_submit.gate import check_gate

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"
MATRIX_JSON_PATH = REPO_ROOT / "artifacts" / "aws_braket_runs" / "live_braket_63_matrix.json"

BENCHMARK_CIRCUITS: list[str] = [
    "bell_2q.fyn",
    "grover_3q_101.fyn",
    "qft_4q_roundtrip.fyn",
    "tfim_4q_trotter.fyn",
    "bv_5q_s1011.fyn",
    "complex_teleported_grover_6q.fyn",
    "ghz_8q.fyn",
]

BRAKET_TARGETS: list[dict[str, Any]] = [
    {
        "target": "sv1",
        "chip": "iqm_garnet",
        "dialect": "qasm3-braket",
        "device_arn": "arn:aws:braket:::device/quantum-simulator/amazon/sv1",
        "region": "us-east-1",
        "shots": 1000,
        "expect_completed": True,
    },
    {
        "target": "dm1",
        "chip": "iqm_garnet",
        "dialect": "qasm3-braket",
        "device_arn": "arn:aws:braket:::device/quantum-simulator/amazon/dm1",
        "region": "us-east-1",
        "shots": 1000,
        "expect_completed": True,
    },
    {
        "target": "iqm_garnet",
        "chip": "iqm_garnet",
        "dialect": "qasm3-braket",
        "device_arn": "arn:aws:braket:eu-north-1::device/qpu/iqm/Garnet",
        "region": "eu-north-1",
        "shots": 100,
        "expect_completed": False,
    },
    {
        "target": "iqm_emerald",
        "chip": "iqm_emerald",
        "dialect": "qasm3-braket",
        "device_arn": "arn:aws:braket:eu-north-1::device/qpu/iqm/Emerald",
        "region": "eu-north-1",
        "shots": 100,
        "expect_completed": False,
    },
    {
        "target": "rigetti_cepheus_1_108q",
        "chip": "rigetti_cepheus_1",
        "dialect": "qasm3-braket",
        "device_arn": "arn:aws:braket:us-west-1::device/qpu/rigetti/Cepheus-1-108Q",
        "region": "us-west-1",
        "shots": 100,
        "expect_completed": False,
    },
    {
        "target": "ionq_forte_1",
        "chip": "ionq_forte_1",
        "dialect": "qasm3-braket",
        "device_arn": "arn:aws:braket:us-east-1::device/qpu/ionq/Forte-1",
        "region": "us-east-1",
        "shots": 100,
        "expect_completed": False,
    },
    {
        "target": "ionq_forte_enterprise_1",
        "chip": "ionq_forte_enterprise_1",
        "dialect": "qasm3-braket",
        "device_arn": "arn:aws:braket:us-east-1::device/qpu/ionq/Forte-Enterprise-1",
        "region": "us-east-1",
        "shots": 100,
        "expect_completed": False,
    },
    {
        "target": "aqt_ibex_q1",
        "chip": "aqt_ibex_q1",
        "dialect": "qasm3-braket",
        "device_arn": "arn:aws:braket:eu-north-1::device/qpu/aqt/Ibex-Q1",
        "region": "eu-north-1",
        "shots": 100,
        "expect_completed": False,
    },
    {
        "target": "quera_aquila",
        "chip": "quera_aquila",
        "dialect": "ahs-json",
        "device_arn": "arn:aws:braket:us-east-1::device/qpu/quera/Aquila",
        "region": "us-east-1",
        "shots": 100,
        "expect_completed": False,
    },
]

EXISTING_TASKS: dict[tuple[str, str], str] = {
    ("sv1", "bell_2q.fyn"): "arn:aws:braket:us-east-1:111120148237:quantum-task/28e2acb8-a2be-4ae1-87c1-a4d6b35ef691",
    ("sv1", "grover_3q_101.fyn"): "arn:aws:braket:us-east-1:111120148237:quantum-task/fdd0dbc0-f4ac-41c8-b594-d84171e7650b",
    ("sv1", "bv_5q_s1011.fyn"): "arn:aws:braket:us-east-1:111120148237:quantum-task/2be962ea-a5ea-4dd4-9c7d-da734dbf35f9",
    ("quera_aquila", "grover_3q_101.fyn"): "arn:aws:braket:us-east-1:111120148237:quantum-task/f5f57495-7ce4-4991-be44-a775907d4e5d",
    ("iqm_garnet", "bell_2q.fyn"): "arn:aws:braket:eu-north-1:111120148237:quantum-task/d53550e6-bd5b-4213-8260-82ac5510893b",
    ("iqm_garnet", "grover_3q_101.fyn"): "arn:aws:braket:eu-north-1:111120148237:quantum-task/bc07fd36-ca34-47e5-aa37-5929283b1329",
    ("aqt_ibex_q1", "bell_2q.fyn"): "arn:aws:braket:eu-north-1:111120148237:quantum-task/bee3aa8a-33d9-46b6-896b-81bf4e81bf83",
    ("aqt_ibex_q1", "grover_3q_101.fyn"): "arn:aws:braket:eu-north-1:111120148237:quantum-task/970d708b-626e-4e31-90f7-5f2be54712af",
}

BATCH1_SUBMITTED_TASKS: dict[tuple[str, str], str] = {
    ("quera_aquila", "bell_2q.fyn"): "arn:aws:braket:us-east-1:111120148237:quantum-task/04e338ad-a9b0-4871-a319-119f6aec918b",
    ("quera_aquila", "bv_5q_s1011.fyn"): "arn:aws:braket:us-east-1:111120148237:quantum-task/25bd0e33-d388-4d60-b45f-168199876ce6",
    ("quera_aquila", "complex_teleported_grover_6q.fyn"): "arn:aws:braket:us-east-1:111120148237:quantum-task/27e3db90-8dc5-4411-a967-3d84846ac549",
    ("quera_aquila", "ghz_8q.fyn"): "arn:aws:braket:us-east-1:111120148237:quantum-task/bf76d7e1-b306-42e7-9208-8c6faddbfe8c",
    ("quera_aquila", "qft_4q_roundtrip.fyn"): "arn:aws:braket:us-east-1:111120148237:quantum-task/0528da33-a1f4-4ff0-b9c1-ac02a3e74c2e",
    ("quera_aquila", "tfim_4q_trotter.fyn"): "arn:aws:braket:us-east-1:111120148237:quantum-task/9bdbfd1f-0e21-4611-9feb-ac087f79962f",
    ("aqt_ibex_q1", "qft_4q_roundtrip.fyn"): "arn:aws:braket:eu-north-1:111120148237:quantum-task/de2edfcb-849d-4c55-a8df-41b96fbbd167",
    ("aqt_ibex_q1", "tfim_4q_trotter.fyn"): "arn:aws:braket:eu-north-1:111120148237:quantum-task/3f908489-1ff2-4190-8aac-c30594b6789c",
}


def _compile_cell(
    t_info: dict[str, Any],
    circuit_name: str,
    work_dir: Path,
) -> tuple[dict[str, Any], Any, Any]:
    target = str(t_info["target"])
    chip = str(t_info["chip"])
    dialect = str(t_info["dialect"])
    shots = int(t_info["shots"])

    src_path = EXAMPLES_DIR / circuit_name
    bohr = optimize_bohr(
        compile_feynman_to_bohr(src_path.read_text(encoding="utf-8")),
        opt_level=3,
    )
    mxw = compile_bohr_to_maxwell(
        bohr,
        target_chip=chip,
        dialect=dialect,
        opt_level=3,
        shots=shots,
    )

    cell_dir = work_dir / f"{target}__{circuit_name.replace('.fyn', '')}"
    cell_dir.mkdir(parents=True, exist_ok=True)
    ext = ".json" if dialect == "ahs-json" else ".qasm"
    art_path = cell_dir / f"program{ext}"
    man_path = cell_dir / "program.manifest.json"
    art_path.write_bytes(mxw.artifact_text.encode("utf-8"))
    man_path.write_text(json.dumps(mxw.manifest, indent=2), encoding="utf-8", newline="\n")

    gate_res = check_gate(man_path, art_path, shots=shots, max_cost_usd=50.0)
    return t_info, mxw, gate_res


def _validate_prepared_cell(
    t_info: dict[str, Any],
    circuit_name: str,
    gate_res: Any,
) -> None:
    target = str(t_info["target"])
    device_arn = str(t_info["device_arn"])
    region = str(t_info["region"])

    resolved_arn, resolved_region = resolve_braket_target(
        gate_res.target_chip, target
    )
    assert resolved_arn == device_arn, f"{target}: {resolved_arn} != {device_arn}"
    assert resolved_region == region, f"{target}: {resolved_region} != {region}"

    source_text = gate_res.artifact_bytes.decode("utf-8")
    if target in ("sv1", "dm1"):
        sv1_qasm, clbit_map = _prepare_sv1_openqasm(source_text, gate_res.manifest)
        assert "OPENQASM 3.0;" in sv1_qasm
        assert "#pragma braket verbatim" not in sv1_qasm
        assert "qubit[" in sv1_qasm
        assert " = measure q[" in sv1_qasm
        assert len(clbit_map) >= 1
    elif target == "quera_aquila":
        ahs_data = json.loads(source_text)
        assert ahs_data["braketSchemaHeader"]["name"] == "braket.ir.ahs.program"
        sites = ahs_data["setup"]["ahs_register"]["sites"]
        assert len(sites) >= 2
        coords = [(float(s[0]), float(s[1])) for s in sites]
        for x, y in coords:
            assert 0.0 <= x <= 7.5e-5, f"{circuit_name}: x={x} out of Aquila bounds"
            assert 0.0 <= y <= 7.6e-5, f"{circuit_name}: y={y} out of Aquila bounds"
        for i in range(len(coords)):
            for j in range(i + 1, len(coords)):
                dist = math.hypot(coords[i][0] - coords[j][0], coords[i][1] - coords[j][1])
                assert dist >= 4.0e-6 - 1e-9, f"{circuit_name}: site distance {dist} < 4um"
    else:
        qpu_qasm = _adapt_qpu_verbatim_openqasm(source_text, device_arn)
        assert source_text == qpu_qasm, f"{target} {circuit_name}: raw artifact required adaptation"
        assert "#pragma braket verbatim" in qpu_qasm
        for line in qpu_qasm.splitlines():
            s = line.strip()
            if not s or s.startswith(("OPENQASM", "bit[", "#pragma", "box", "}", "c[")):
                continue
            g_name = s.split("(")[0].split()[0]
            if target in ("iqm_garnet", "iqm_emerald"):
                assert g_name in ("prx", "cz"), f"{target} {circuit_name}: illegal gate {g_name}"
                for m_q in re.finditer(r"\$(\d+)", s):
                    q_idx = int(m_q.group(1))
                    max_q = 20 if target == "iqm_garnet" else 54
                    assert 1 <= q_idx <= max_q
            elif target == "rigetti_cepheus_1_108q":
                assert g_name in ("rx", "rz", "cz"), f"{target} {circuit_name}: illegal gate {g_name}"
                if g_name == "rx":
                    assert "rx(1.5707963267948966)" in s, f"Non-pi/2 rx on Cepheus: {s}"
                for m_q in re.finditer(r"\$(\d+)", s):
                    assert int(m_q.group(1)) != 8, f"Missing qubit $8 used on Cepheus: {s}"
                m_2q = re.search(r"\$(\d+)\s*,\s*\$(\d+)", s)
                if m_2q:
                    u, v = int(m_2q.group(1)), int(m_2q.group(2))
                    assert abs(u - v) in (1, 9), f"Illegal Cepheus edge ({u}, {v})"
            elif target in ("ionq_forte_1", "ionq_forte_enterprise_1"):
                assert g_name in ("gpi", "gpi2", "zz"), f"{target} {circuit_name}: illegal gate {g_name}"
                m_p = re.search(r"\(([^)]+)\)", s)
                if m_p:
                    val = float(m_p.group(1))
                    if g_name == "zz":
                        assert -math.pi / 2.0 <= val <= math.pi / 2.0, (
                            f"Out-of-range IonQ zz angle: {s}"
                        )
                    else:
                        assert 0.0 <= val <= 2.0 * math.pi, (
                            f"Negative/unwrapped IonQ angle: {s}"
                        )
            elif target == "aqt_ibex_q1":
                assert g_name in ("prx", "rz", "xx"), f"{target} {circuit_name}: illegal gate {g_name}"


def test_compile_and_validate_all_63_parallel(tmp_path: Path) -> None:
    """Compile and validate all 63 (7 circuits x 9 Braket targets) cells in parallel."""
    pairs = [
        (t_info, cname)
        for t_info in BRAKET_TARGETS
        for cname in BENCHMARK_CIRCUITS
    ]
    assert len(pairs) == 63

    results: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = {
            pool.submit(_compile_cell, t_info, cname, tmp_path): (t_info["target"], cname)
            for t_info, cname in pairs
        }
        for fut in as_completed(futs):
            t_info, _mxw, gate_res = fut.result()
            cname = futs[fut][1]
            _validate_prepared_cell(t_info, cname, gate_res)
            results.append((str(t_info["target"]), cname))

    assert len(results) == 63


def test_cassette_all_63_parallel(tmp_path: Path) -> None:
    """Execute all 63 cells in parallel through BraketAdapter cassette/simulator mode."""
    pairs = [
        (t_info, cname)
        for t_info in BRAKET_TARGETS
        for cname in BENCHMARK_CIRCUITS
    ]

    def _run_one(t_info: dict[str, Any], cname: str) -> dict[str, Any]:
        _, mxw, gate_res = _compile_cell(t_info, cname, tmp_path)
        adapter = BraketAdapter(braket_device=str(t_info["target"]))
        receipt = adapter.submit(
            gate_res,
            shots=int(t_info["shots"]),
            program=mxw,
            cassette_dir=tmp_path / "cassettes" / str(t_info["target"]),
            live=False,
        )
        assert receipt.provider == "braket"
        assert receipt.shots == int(t_info["shots"])
        assert sum(receipt.histogram.counts.values()) > 0
        return receipt.to_dict()

    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(_run_one, t_info, cname) for t_info, cname in pairs]
        receipts = [f.result() for f in as_completed(futs)]

    assert len(receipts) == 63


def execute_live_63_matrix_parallel(
    max_workers: int = 32,
    sim_wait_seconds: float = 120.0,
    qpu_wait_seconds: float = 2.0,
) -> dict[str, Any]:
    """Run all 63 live AWS Braket benchmark tasks in parallel (reusing the 8 existing tasks)."""
    import boto3

    work_dir = REPO_ROOT / "artifacts" / "aws_braket_runs" / "compiled_63"
    work_dir.mkdir(parents=True, exist_ok=True)
    MATRIX_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Load any previously saved non-FAILED matrix entries so re-runs are 100% idempotent
    saved_arns: dict[tuple[str, str], str] = {
        **EXISTING_TASKS,
        **BATCH1_SUBMITTED_TASKS,
    }
    saved_completed: dict[tuple[str, str], dict[str, Any]] = {}
    if MATRIX_JSON_PATH.exists():
        try:
            prev = json.loads(MATRIX_JSON_PATH.read_text(encoding="utf-8"))
            for entry in prev.get("tasks", []):
                arn = entry.get("quantum_task_arn", "")
                st = entry.get("status", "")
                if arn.startswith("arn:aws:braket:") and st not in ("FAILED", "CANCELLED"):
                    k = (str(entry["target"]), str(entry["circuit"]))
                    saved_arns[k] = str(arn)
                    if st == "COMPLETED" and entry.get("counts"):
                        saved_completed[k] = entry
        except Exception:
            pass

    # Pre-ensure S3 buckets in all 3 regions before launching 63 parallel workers
    probe_adapter = BraketAdapter()
    for reg in ("us-east-1", "us-west-1", "eu-north-1"):
        sess = boto3.Session(region_name=reg)
        sts = sess.client("sts", region_name=reg)
        acct = str(sts.get_caller_identity()["Account"])
        with BraketAdapter._CACHE_LOCK:
            BraketAdapter._ACCOUNT_CACHE[reg] = acct
        probe_adapter._discover_or_create_braket_bucket(sess, reg, acct)

    pairs = [
        (t_info, cname)
        for t_info in BRAKET_TARGETS
        for cname in BENCHMARK_CIRCUITS
    ]

    def _execute_one_live(t_info: dict[str, Any], cname: str) -> dict[str, Any]:
        target = str(t_info["target"])
        device_arn = str(t_info["device_arn"])
        region = str(t_info["region"])
        shots = int(t_info["shots"])
        expect_completed = bool(t_info["expect_completed"])

        _, mxw, gate_res = _compile_cell(t_info, cname, work_dir)
        source_text = gate_res.artifact_bytes.decode("utf-8")
        num_clbits = _resolve_num_clbits(source_text, gate_res.manifest)
        is_ahs = str(t_info["dialect"]) == "ahs-json" or device_arn.endswith("/Aquila")
        is_simulator = "quantum-simulator/amazon/" in device_arn

        adapter = BraketAdapter(
            braket_device=target,
            wait_timeout_seconds=sim_wait_seconds if expect_completed else qpu_wait_seconds,
        )

        key = (target, cname)
        reused = key in saved_arns
        if reused:
            if key in saved_completed:
                prev_entry = saved_completed[key]
                return {
                    "target": target,
                    "chip": str(t_info["chip"]),
                    "circuit": cname,
                    "logical_qubits": int(mxw.num_qubits),
                    "dialect": str(t_info["dialect"]),
                    "device_arn": device_arn,
                    "region": region,
                    "shots": int(prev_entry.get("shots", shots)),
                    "quantum_task_arn": str(prev_entry["quantum_task_arn"]),
                    "status": "COMPLETED",
                    "reused_existing_task": key in EXISTING_TASKS,
                    "s3_bucket": str(prev_entry.get("s3_bucket", "")),
                    "s3_directory": str(prev_entry.get("s3_directory", "")),
                    "queue_info": prev_entry.get("queue_info"),
                    "counts": dict(prev_entry["counts"]),
                    "probabilities": dict(prev_entry["probabilities"]),
                    "artifact_sha256": str(prev_entry.get("artifact_sha256", gate_res.computed_sha256)),
                }

            task_arn = saved_arns[key]
            session = boto3.Session(region_name=region)
            braket = session.client("braket", region_name=region)
            deadline = time.monotonic() + (sim_wait_seconds if expect_completed else 1.0)
            task_info = braket.get_quantum_task(
                quantumTaskArn=task_arn, additionalAttributeNames=["QueueInfo"]
            )
            status = str(task_info.get("status", "QUEUED"))
            while status not in ("COMPLETED", "FAILED", "CANCELLED") and time.monotonic() < deadline:
                time.sleep(1.5)
                task_info = braket.get_quantum_task(
                    quantumTaskArn=task_arn, additionalAttributeNames=["QueueInfo"]
                )
                status = str(task_info.get("status", status))

            bucket = str(task_info.get("outputS3Bucket", ""))
            s3_dir = str(task_info.get("outputS3Directory", ""))
            counts: dict[str, int] = {}
            probs: dict[str, float] = {}
            if status == "COMPLETED" and bucket and s3_dir:
                s3 = session.client("s3", region_name=region)
                obj = s3.get_object(Bucket=bucket, Key=f"{s3_dir.rstrip('/')}/results.json")
                res_data = json.loads(obj["Body"].read().decode("utf-8"))
                clbit_qubit_map: list[int] = list(range(num_clbits))
                clbit_phys_map: dict[int, int] = {}
                if is_simulator:
                    _, clbit_qubit_map = _prepare_sv1_openqasm(source_text, gate_res.manifest)
                elif not is_ahs:
                    qpu_qasm = _adapt_qpu_verbatim_openqasm(source_text, device_arn)
                    clbit_phys_map = _extract_qpu_clbit_phys_map(
                        qpu_qasm, num_clbits, gate_res.manifest
                    )
                hist = adapter._parse_braket_result(
                    result_data=res_data,
                    num_clbits=num_clbits,
                    shots=int(task_info.get("shots", shots)),
                    is_ahs=is_ahs,
                    is_simulator=is_simulator,
                    clbit_qubit_map=clbit_qubit_map,
                    clbit_phys_map=clbit_phys_map,
                )
                counts = dict(hist.counts)
                probs = dict(hist.probabilities)

            return {
                "target": target,
                "chip": str(t_info["chip"]),
                "circuit": cname,
                "logical_qubits": int(mxw.num_qubits),
                "dialect": str(t_info["dialect"]),
                "device_arn": device_arn,
                "region": region,
                "shots": int(task_info.get("shots", shots)),
                "quantum_task_arn": task_arn,
                "status": status,
                "reused_existing_task": key in EXISTING_TASKS,
                "s3_bucket": bucket,
                "s3_directory": s3_dir,
                "queue_info": task_info.get("queueInfo"),
                "counts": counts,
                "probabilities": probs,
                "artifact_sha256": gate_res.computed_sha256,
            }

        receipt = adapter.submit(gate_res, shots=shots, program=mxw, live=True)
        return {
            "target": target,
            "chip": str(t_info["chip"]),
            "circuit": cname,
            "logical_qubits": int(mxw.num_qubits),
            "dialect": str(t_info["dialect"]),
            "device_arn": device_arn,
            "region": region,
            "shots": shots,
            "quantum_task_arn": receipt.job_id,
            "status": receipt.status,
            "reused_existing_task": False,
            "s3_bucket": receipt.metadata.get("s3_bucket", ""),
            "s3_directory": receipt.metadata.get("s3_directory", ""),
            "queue_info": receipt.metadata.get("queue_info"),
            "counts": dict(receipt.histogram.counts) if receipt.status == "COMPLETED" else {},
            "probabilities": (
                dict(receipt.histogram.probabilities) if receipt.status == "COMPLETED" else {}
            ),
            "artifact_sha256": receipt.artifact_sha256,
        }

    t0 = time.monotonic()
    entries: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        fut_map = {
            pool.submit(_execute_one_live, t_info, cname): (t_info["target"], cname)
            for t_info, cname in pairs
        }
        for fut in as_completed(fut_map):
            target, cname = fut_map[fut]
            res = fut.result()
            entries.append(res)
            MATRIX_JSON_PATH.write_text(
                json.dumps({"total_tasks": len(entries), "tasks": entries}, indent=2),
                encoding="utf-8",
            )
            print(
                f"[{len(entries):02d}/63] {target:25s} | {cname:33s} | "
                f"{res['status']:10s} | {res['quantum_task_arn']}",
                flush=True,
            )

    # Final parallel status refresh for any non-COMPLETED tasks
    def _refresh_entry(entry: dict[str, Any]) -> dict[str, Any]:
        if entry["status"] == "COMPLETED" and entry["counts"]:
            return entry
        region = str(entry["region"])
        task_arn = str(entry["quantum_task_arn"])
        session = boto3.Session(region_name=region)
        braket = session.client("braket", region_name=region)
        if entry["target"] in ("sv1", "dm1"):
            deadline = time.monotonic() + 120.0
            while entry["status"] not in ("COMPLETED", "FAILED", "CANCELLED") and time.monotonic() < deadline:
                time.sleep(2.0)
                info = braket.get_quantum_task(
                    quantumTaskArn=task_arn, additionalAttributeNames=["QueueInfo"]
                )
                entry["status"] = str(info.get("status", entry["status"]))
                entry["queue_info"] = info.get("queueInfo")
        else:
            info = braket.get_quantum_task(
                quantumTaskArn=task_arn, additionalAttributeNames=["QueueInfo"]
            )
            entry["status"] = str(info.get("status", entry["status"]))
            entry["queue_info"] = info.get("queueInfo")

        if entry["status"] == "COMPLETED" and not entry["counts"]:
            t_info = next(t for t in BRAKET_TARGETS if t["target"] == entry["target"])
            _, _, gate_res = _compile_cell(t_info, entry["circuit"], work_dir)
            source_text = gate_res.artifact_bytes.decode("utf-8")
            num_clbits = _resolve_num_clbits(source_text, gate_res.manifest)
            is_ahs = entry["dialect"] == "ahs-json"
            is_sim = entry["target"] in ("sv1", "dm1")
            s3 = session.client("s3", region_name=region)
            obj = s3.get_object(
                Bucket=entry["s3_bucket"],
                Key=f"{str(entry['s3_directory']).rstrip('/')}/results.json",
            )
            res_data = json.loads(obj["Body"].read().decode("utf-8"))
            clbit_qubit_map = list(range(num_clbits))
            clbit_phys_map: dict[int, int] = {}
            if is_sim:
                _, clbit_qubit_map = _prepare_sv1_openqasm(source_text, gate_res.manifest)
            elif not is_ahs:
                qpu_qasm = _adapt_qpu_verbatim_openqasm(source_text, entry["device_arn"])
                clbit_phys_map = _extract_qpu_clbit_phys_map(
                    qpu_qasm, num_clbits, gate_res.manifest
                )
            hist = probe_adapter._parse_braket_result(
                result_data=res_data,
                num_clbits=num_clbits,
                shots=int(entry["shots"]),
                is_ahs=is_ahs,
                is_simulator=is_sim,
                clbit_qubit_map=clbit_qubit_map,
                clbit_phys_map=clbit_phys_map,
            )
            entry["counts"] = dict(hist.counts)
            entry["probabilities"] = dict(hist.probabilities)
        return entry

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        entries = list(pool.map(_refresh_entry, entries))

    target_order = {t["target"]: idx for idx, t in enumerate(BRAKET_TARGETS)}
    circuit_order = {c: idx for idx, c in enumerate(BENCHMARK_CIRCUITS)}
    entries.sort(key=lambda e: (target_order[e["target"]], circuit_order[e["circuit"]]))

    elapsed = round(time.monotonic() - t0, 2)
    status_counts: dict[str, int] = {}
    for e in entries:
        st = str(e["status"])
        status_counts[st] = status_counts.get(st, 0) + 1

    report = {
        "schema_version": "1.0",
        "account_id": "111120148237",
        "total_tasks": len(entries),
        "elapsed_seconds": elapsed,
        "status_summary": status_counts,
        "targets": [t["target"] for t in BRAKET_TARGETS],
        "circuits": BENCHMARK_CIRCUITS,
        "tasks": entries,
    }
    MATRIX_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    MATRIX_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    import shutil

    shutil.rmtree(work_dir, ignore_errors=True)
    return report


def test_rigetti_cepheus_108q_registry_and_o3_synthesis() -> None:
    """Verify Rigetti Cepheus-1-108Q 12x9 topology, native cz synthesis at -O3, and BraketAdapter lock."""
    from fbm import compile_source_to_maxwell
    from maxwell import load_chip

    chip = load_chip("rigetti_cepheus_1")
    assert chip.qubits == 108
    assert chip.topology == "grid_108"
    assert chip.missing_qubits == (8,)
    assert chip.native_gates == ("rx", "rz", "cz")
    assert chip.entangler == "cz"
    assert chip.secondary_entanglers == ()

    edges = chip.get_coupling_edges()
    assert len(edges) == 386
    for u, v in edges:
        assert u != 8 and v != 8
        assert abs(u - v) in (1, 9)

    grover_src = (EXAMPLES_DIR / "grover_3q_101.fyn").read_text(encoding="utf-8")
    res = compile_source_to_maxwell(
        grover_src,
        target_chip="rigetti_cepheus_1",
        dialect="qasm3-braket",
        opt_level=3,
    )
    ops = {inst.op for inst in res.maxwell_result.program.instructions}
    assert "iswap" not in ops
    assert ops.issubset({"rx", "rz", "cz", "measure"})
    assert "rx(3.14159" not in res.maxwell_result.artifact_text
    assert "$8" not in res.maxwell_result.artifact_text

    qft_src = (EXAMPLES_DIR / "qft_4q_roundtrip.fyn").read_text(encoding="utf-8")
    qft_res = compile_source_to_maxwell(
        qft_src,
        target_chip="rigetti_cepheus_1",
        dialect="qasm3-braket",
        opt_level=3,
    )
    assert qft_res.maxwell_result.manifest["metrics"]["count_2q"] == 0
    assert hasattr(BraketAdapter, "_CACHE_LOCK")


@pytest.mark.skipif(
    os.environ.get("FBM_LIVE_BRAKET_63") != "1",
    reason="Set FBM_LIVE_BRAKET_63=1 to run the live 63-task AWS Braket matrix",
)
def test_live_63_matrix_parallel() -> None:
    report = execute_live_63_matrix_parallel(max_workers=32)
    assert report["total_tasks"] == 63
    for task in report["tasks"]:
        assert task["quantum_task_arn"].startswith("arn:aws:braket:")
        assert task["status"] in ("COMPLETED", "QUEUED", "RUNNING", "CREATED")
        if task["target"] in ("sv1", "dm1", "rigetti_cepheus_1_108q"):
            assert task["status"] == "COMPLETED"
        if task["status"] == "COMPLETED":
            assert sum(task["counts"].values()) == task["shots"]


if __name__ == "__main__":
    rep = execute_live_63_matrix_parallel(max_workers=32)
    print(json.dumps(rep["status_summary"], indent=2))
