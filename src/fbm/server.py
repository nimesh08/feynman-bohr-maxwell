"""HTTP and JSON-RPC 2.0 server for multi-language SDK integration (`fbm serve`)."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

from bohr import dump_bhr, load_bhr_json, optimize_bohr, to_bhr_dict
from feynman import compile_feynman_to_bohr
from maxwell import compile_bohr_to_maxwell
from maxwell.ir import dump_mxw, to_mxw_dict
from maxwell.registry.loader import list_chip_ids, load_chip_profile
from maxwell_submit import simulate_maxwell_program


def handle_rpc_call(method: str, params: dict[str, Any]) -> Any:
    """Dispatch a single JSON-RPC method call and return its result."""
    if method == "fbm.chips":
        chips = list_chip_ids()
        return {"chips": chips, "count": len(chips)}

    if method == "maxwell.list_chips":
        return list_chip_ids()

    if method == "fbm.chip_info":
        chip_id = str(params.get("chip_id") or params.get("chip") or "ibm_heron_r2")
        prof = load_chip_profile(chip_id)
        return {
            "id": prof.id,
            "vendor": prof.vendor,
            "modality": prof.modality,
            "num_qubits": prof.num_qubits,
            "topology": prof.topology_type,
            "native_1q_gates": list(prof.native_1q_gates),
            "native_2q_gates": list(prof.native_2q_gates),
            "default_dialect": prof.default_dialect,
        }

    if method == "fbm.compile_feynman":
        source = str(params["source"])
        opt_level = int(params.get("opt_level", 2))
        dag = compile_feynman_to_bohr(source)
        if opt_level > 0:
            dag = optimize_bohr(dag, opt_level=opt_level)
        return {
            "bhr": dump_bhr(dag),
            "bhr_json": to_bhr_dict(dag),
        }

    if method == "fbm.optimize_bohr":
        bhr_json = params["bhr_json"]
        opt_level = int(params.get("opt_level", 3))
        dag = load_bhr_json(bhr_json)
        opt_dag = optimize_bohr(dag, opt_level=opt_level)
        return {
            "bhr": dump_bhr(opt_dag),
            "bhr_json": to_bhr_dict(opt_dag),
        }

    if method in ("fbm.compile_to_maxwell", "fbm.compile"):
        target_chip = str(params.get("target_chip") or params.get("chip") or "ibm_heron_r2")
        opt_level = int(params.get("opt_level", 3))
        dialect = params.get("dialect") or params.get("emit")
        shots = int(params.get("shots", 1024))
        simulate = bool(params.get("simulate", False))

        if "source" in params:
            dag = compile_feynman_to_bohr(str(params["source"]))
        elif "bhr_json" in params:
            dag = load_bhr_json(params["bhr_json"])
        else:
            raise ValueError("Provide either 'source' (.fyn) or 'bhr_json'.")

        opt_dag = optimize_bohr(dag, opt_level=opt_level)
        res = compile_bohr_to_maxwell(
            opt_dag,
            target_chip=target_chip,
            opt_level=opt_level,
            dialect=dialect,
            shots=shots,
        )
        manifest = dict(res.manifest)
        manifest.setdefault("chip", manifest.get("chip_id", target_chip))
        out: dict[str, Any] = {
            "mxw": dump_mxw(res.program),
            "mxw_json": to_mxw_dict(res.program),
            "artifact_text": res.artifact_text,
            "manifest": manifest,
        }
        if simulate:
            sim = simulate_maxwell_program(res.program, shots=shots)
            out["histogram"] = sim.histogram.to_dict()
            out["counts"] = sim.histogram.counts
            out["exact_probabilities"] = sim.exact_probabilities
        return out

    if method in ("fbm.simulate", "maxwell.simulate"):
        target_chip = str(params.get("target_chip") or params.get("chip") or "ibm_heron_r2")
        opt_level = int(params.get("opt_level", 3))
        shots = int(params.get("shots", 1024))
        seed = int(params.get("seed", 42))
        if "source" in params:
            dag = compile_feynman_to_bohr(str(params["source"]))
        elif "bhr_json" in params:
            dag = load_bhr_json(params["bhr_json"])
        else:
            raise ValueError("Provide either 'source' (.fyn) or 'bhr_json'.")
        opt_dag = optimize_bohr(dag, opt_level=opt_level)
        res = compile_bohr_to_maxwell(
            opt_dag,
            target_chip=target_chip,
            opt_level=opt_level,
            shots=shots,
        )
        sim = simulate_maxwell_program(res.program, shots=shots, seed=seed)
        return {
            "histogram": sim.histogram.to_dict(),
            "counts": sim.histogram.counts,
            "probabilities": sim.histogram.probabilities,
            "exact_probabilities": sim.exact_probabilities,
            "fidelity_estimate": sim.fidelity_estimate,
        }

    raise ValueError(f"Unknown RPC method '{method}'.")


class FBMRpcHandler(BaseHTTPRequestHandler):
    """HTTP handler serving JSON-RPC 2.0 on `/rpc` and health check on `/health`."""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send_json(200, {"status": "ok", "service": "fbm-rpc", "version": "1.0.0"})
        elif self.path == "/chips":
            self._send_json(200, handle_rpc_call("fbm.chips", {}))
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
        try:
            req = json.loads(raw)
        except json.JSONDecodeError as exc:
            self._send_json(
                400,
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}},
            )
            return

        if self.path == "/v1/compile" and "method" not in req:
            try:
                result = handle_rpc_call("fbm.compile", req)
                self._send_json(200, result)
            except Exception as exc:  # noqa: BLE001
                self._send_json(400, {"error": str(exc)})
            return

        req_id = req.get("id", 1)
        method = req.get("method", "fbm.compile_to_maxwell")
        params = req.get("params", {})
        try:
            result = handle_rpc_call(method, params)
            self._send_json(200, {"jsonrpc": "2.0", "id": req_id, "result": result})
        except Exception as exc:  # noqa: BLE001
            self._send_json(
                200,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32000, "message": str(exc)},
                },
            )

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def create_server(host: str = "127.0.0.1", port: int = 8080) -> HTTPServer:
    """Create an HTTPServer bound to `(host, port)` without blocking."""
    return HTTPServer((host, port), FBMRpcHandler)
