"""Language-agnostic JSON-RPC 2.0 (stdio) and HTTP microservice server for FBM."""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

from bohr import dump_bhr, load_bhr, load_bhr_json, optimize_bohr, to_bhr_dict
from fbm import (
    compile_and_simulate,
    compile_source_to_maxwell,
    list_chip_ids,
    load_chip,
    run_benchmark_suite,
    submit_artifact,
)
from feynman import compile_feynman_to_bohr
from maxwell.ir import dump_mxw, dump_mxw_json
from maxwell_submit import simulate_maxwell_program


def handle_rpc_call(method: str, params: dict[str, Any]) -> dict[str, Any]:
    """Dispatch a single JSON-RPC method call and return a JSON-serializable dict."""
    if method in ("fbm.compile_to_bohr", "feynman.compile"):
        source = str(params.get("source", ""))
        opt_level = int(params.get("opt_level", 2))
        prog = compile_feynman_to_bohr(source)
        opt_prog = optimize_bohr(prog, opt_level=opt_level)
        return {
            "bhr": dump_bhr(opt_prog),
            "bhr_json": to_bhr_dict(opt_prog),
            "num_qubits": opt_prog.num_qubits,
            "num_clbits": opt_prog.num_clbits,
            "op_count": len(opt_prog.ops),
        }

    if method in ("bohr.optimize",):
        opt_level = int(params.get("opt_level", 3))
        if "bhr_json" in params:
            b_in = params["bhr_json"]
            prog = (
                load_bhr_json(json.dumps(b_in))
                if isinstance(b_in, dict)
                else load_bhr_json(str(b_in))
            )
        else:
            prog = load_bhr(str(params.get("bhr", "")))
        opt_prog = optimize_bohr(prog, opt_level=opt_level)
        return {
            "bhr": dump_bhr(opt_prog),
            "bhr_json": to_bhr_dict(opt_prog),
            "op_count_before": len(prog.ops),
            "op_count_after": len(opt_prog.ops),
        }

    if method in ("fbm.compile_to_maxwell", "maxwell.compile", "fbm.compile"):
        source_in: str | dict[str, Any]
        raw_src = params.get("source", "")
        if "bhr_json" in params and params["bhr_json"] is not None:
            source_in = params["bhr_json"]
        elif isinstance(raw_src, dict):
            source_in = raw_src
        else:
            source_in = str(raw_src)
        target_chip = str(params.get("target_chip", params.get("chip", "ibm_fez")))
        opt_level = int(params.get("opt_level", 3))
        dialect = params.get("dialect")
        shots = int(params.get("shots", 1024))
        seed = int(params.get("seed", 42))
        simulate = bool(params.get("simulate", False))
        noisy = bool(params.get("noisy", False))

        res = compile_source_to_maxwell(
            source=source_in,
            target_chip=target_chip,
            opt_level=opt_level,
            dialect=dialect,
            shots=shots,
            seed=seed,
        )
        out: dict[str, Any] = {
            "target_chip": res.maxwell_result.target_chip,
            "dialect": res.maxwell_result.dialect,
            "artifact_text": res.maxwell_result.artifact_text,
            "manifest": res.maxwell_result.manifest,
            "bhr": res.bhr_text,
            "bhr_json": json.loads(res.bhr_json),
            "mxw": dump_mxw(res.maxwell_result.program),
            "mxw_json": json.loads(dump_mxw_json(res.maxwell_result.program)),
            "routing_swaps": res.maxwell_result.routed_swaps,
            "unitary_fidelity": res.maxwell_result.unitary_fidelity,
        }
        if simulate:
            sim = simulate_maxwell_program(
                res.maxwell_result.program,
                manifest=res.maxwell_result.manifest,
                shots=shots,
                noisy=noisy,
                seed=seed,
            )
            sim_dict = sim.histogram.to_dict()
            out["histogram"] = sim_dict
            out["simulation"] = sim_dict
            out["exact_probabilities"] = sim.probabilities
            out["estimated_fidelity"] = sim.estimated_fidelity
        return out

    if method in ("fbm.chips", "maxwell.chips"):
        chips = []
        for cid in list_chip_ids():
            c = load_chip(cid)
            chips.append(
                {
                    "chip_id": cid,
                    "name": c.name,
                    "vendor": c.vendor,
                    "modality": c.modality,
                    "num_qubits": c.num_qubits,
                    "topology": c.topology,
                    "entangler": c.entangler,
                    "default_dialect": c.default_dialect,
                }
            )
        return {"chips": chips, "count": len(chips)}

    if method in ("fbm.simulate", "maxwell.simulate"):
        source_sim: str | dict[str, Any] = (
            params["bhr_json"]
            if "bhr_json" in params and params["bhr_json"] is not None
            else str(params.get("source", ""))
        )
        target_chip = str(params.get("target_chip", params.get("chip", "ibm_fez")))
        opt_level = int(params.get("opt_level", 3))
        shots = int(params.get("shots", 1024))
        noisy = bool(params.get("noisy", False))
        seed = int(params.get("seed", 42))
        compiled, sim = compile_and_simulate(
            source=source_sim,
            target_chip=target_chip,
            opt_level=opt_level,
            shots=shots,
            noisy=noisy,
            seed=seed,
        )
        return {
            "target_chip": compiled.maxwell_result.target_chip,
            "manifest": compiled.maxwell_result.manifest,
            "histogram": sim.histogram.to_dict(),
            "simulation": sim.histogram.to_dict(),
            "exact_probabilities": sim.probabilities,
            "fidelity_estimate": sim.estimated_fidelity,
            "estimated_fidelity": sim.estimated_fidelity,
        }

    if method in ("fbm.benchmark", "maxwell.benchmark"):
        chips_param = params.get("chips")
        chips_list = [str(c) for c in chips_param] if isinstance(chips_param, list) else None
        circuits_param = params.get("circuits")
        circuits_list = (
            [str(c) for c in circuits_param] if isinstance(circuits_param, list) else None
        )
        opt_level = int(params.get("opt_level", 3))
        shots = int(params.get("shots", 1024))
        entries = run_benchmark_suite(
            chips=chips_list,
            opt_level=opt_level,
            shots=shots,
            circuits=circuits_list,
        )
        entry_dicts = [e.to_dict() for e in entries]
        return {"benchmarks": entry_dicts, "entries": entry_dicts, "count": len(entry_dicts)}

    if method in ("fbm.submit", "maxwell.submit"):
        manifest_in = params.get("manifest")
        artifact_in = str(params.get("artifact_text", params.get("artifact", ""))).encode("utf-8")
        provider = str(params.get("provider", "cassette"))
        shots = int(params.get("shots", 1024))
        max_cost = params.get("max_cost_usd")
        receipt = submit_artifact(
            manifest_path=manifest_in if isinstance(manifest_in, dict) else str(manifest_in),
            artifact_path=artifact_in,
            provider=provider,
            shots=shots,
            max_cost_usd=float(max_cost) if max_cost is not None else None,
            live=bool(params.get("live", False)),
        )
        return receipt.to_dict()

    raise ValueError(f"Unknown RPC method '{method}'")


def process_jsonrpc_line(line: str) -> str | None:
    """Process a single JSON-RPC 2.0 request line and return a serialized JSON response."""
    line = line.strip()
    if not line:
        return None
    req_id = None
    try:
        req = json.loads(line)
        req_id = req.get("id")
        method = str(req.get("method", ""))
        params = req.get("params") or {}
        result = handle_rpc_call(method, params)
        return json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result})
    except Exception as exc:
        return json.dumps(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": str(exc)},
            }
        )


class _FBMHTTPHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return  # Keep HTTP microservice quiet

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path in ("/v1/chips", "/chips"):
            self._send_json(200, handle_rpc_call("fbm.chips", {}))
        elif self.path == "/v1/benchmark":
            self._send_json(200, handle_rpc_call("fbm.benchmark", {}))
        elif self.path == "/health":
            self._send_json(200, {"status": "ok"})
        else:
            self._send_json(404, {"error": f"Unknown endpoint {self.path}"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
        try:
            data = json.loads(body)
            if self.path == "/rpc":
                resp_str = process_jsonrpc_line(body) or "{}"
                self._send_json(200, json.loads(resp_str))
            elif self.path == "/v1/compile":
                self._send_json(200, handle_rpc_call("fbm.compile_to_maxwell", data))
            elif self.path == "/v1/simulate":
                self._send_json(200, handle_rpc_call("fbm.simulate", data))
            elif self.path == "/v1/benchmark":
                self._send_json(200, handle_rpc_call("fbm.benchmark", data))
            elif self.path == "/v1/submit":
                self._send_json(200, handle_rpc_call("fbm.submit", data))
            else:
                self._send_json(404, {"error": f"Unknown POST endpoint {self.path}"})
        except Exception as exc:
            self._send_json(400, {"error": str(exc)})


def run_server(mode: str = "stdio", host: str = "127.0.0.1", port: int = 8080) -> int:
    """Run FBM either in stdio JSON-RPC 2.0 mode or HTTP microservice mode."""
    if mode == "stdio":
        for line in sys.stdin:
            resp = process_jsonrpc_line(line)
            if resp is not None:
                sys.stdout.write(resp + "\n")
                sys.stdout.flush()
        return 0

    server = HTTPServer((host, port), _FBMHTTPHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
