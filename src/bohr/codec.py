"""Serializers, parsers, and schema validators for Bohr (.bhr and .bhr.json)."""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np

from bohr.ir import (
    BohrOp,
    BohrProgram,
    QubitSSA,
    _decode_complex_matrix,
    _encode_complex_matrix,
)

_TOKEN_RE = re.compile(r"^%q[0-9]+_[0-9]+$")


def _canonical_token(tok: str) -> str:
    return str(QubitSSA.parse(tok))


def validate_bhr_json(data: dict[str, Any]) -> None:
    """Validate a `.bhr.json` dictionary against `schemas/bohr_ir.schema.json`."""
    if not isinstance(data, dict):
        raise ValueError("Bohr JSON root must be an object")
    required = {"schema", "module", "num_qubits", "num_bits", "operations"}
    missing = required - set(data.keys())
    if missing:
        raise ValueError(f"Bohr JSON missing required keys: {sorted(missing)}")
    allowed = required | {"metadata"}
    extra = set(data.keys()) - allowed
    if extra:
        raise ValueError(f"Bohr JSON contains unknown keys: {sorted(extra)}")
    if data["schema"] != "fbm.bohr.ir/v1":
        raise ValueError(f"Invalid Bohr schema '{data['schema']}'; expected 'fbm.bohr.ir/v1'")
    if not isinstance(data["module"], str) or not data["module"]:
        raise ValueError("Bohr JSON 'module' must be a non-empty string")
    if not isinstance(data["num_qubits"], int) or data["num_qubits"] < 1:
        raise ValueError("Bohr JSON 'num_qubits' must be an integer >= 1")
    if not isinstance(data["num_bits"], int) or data["num_bits"] < 0:
        raise ValueError("Bohr JSON 'num_bits' must be an integer >= 0")
    if not isinstance(data["operations"], list):
        raise ValueError("Bohr JSON 'operations' must be a list")

    allowed_op_keys = {
        "op",
        "qubits",
        "bits",
        "params",
        "in_tokens",
        "out_tokens",
        "condition",
        "matrix",
        "payload",
    }
    for idx, op in enumerate(data["operations"]):
        if not isinstance(op, dict):
            raise ValueError(f"Operation {idx} must be an object")
        for req in ("op", "qubits", "in_tokens", "out_tokens"):
            if req not in op:
                raise ValueError(f"Operation {idx} missing required field '{req}'")
        extra_op = set(op.keys()) - allowed_op_keys
        if extra_op:
            raise ValueError(f"Operation {idx} has unexpected fields: {sorted(extra_op)}")
        for tok in op["in_tokens"] + op["out_tokens"]:
            if not isinstance(tok, str) or not _TOKEN_RE.match(tok):
                raise ValueError(f"Operation {idx} has invalid SSA token '{tok}'")


def to_bhr_dict(prog: BohrProgram) -> dict[str, Any]:
    """Convert a `BohrProgram` to a schema-compliant dictionary."""
    prog.verify_linearity()
    ops_json: list[dict[str, Any]] = []
    for op in prog.topological_ops(include_alloc=True):
        entry: dict[str, Any] = {
            "op": op.op,
            "qubits": list(op.qubits),
            "in_tokens": [_canonical_token(t) for t in op.in_ssa],
            "out_tokens": [_canonical_token(t) for t in op.out_ssa],
        }
        if op.clbits:
            entry["bits"] = list(op.clbits)
        if op.params:
            entry["params"] = [float(p) for p in op.params]
        if "condition" in op.metadata and op.metadata["condition"] is not None:
            entry["condition"] = op.metadata["condition"]
        if "matrix" in op.metadata and op.metadata["matrix"] is not None:
            mat = op.metadata["matrix"]
            if isinstance(mat, np.ndarray):
                entry["matrix"] = _encode_complex_matrix(mat)
            else:
                entry["matrix"] = mat
        payload = {
            k: v
            for k, v in op.metadata.items()
            if k not in ("condition", "matrix")
        }
        if payload:
            entry["payload"] = payload
        ops_json.append(entry)

    meta = dict(prog.metadata)
    meta["global_phase"] = float(prog.global_phase)
    doc: dict[str, Any] = {
        "schema": "fbm.bohr.ir/v1",
        "module": prog.module_name,
        "num_qubits": max(1, prog.num_qubits),
        "num_bits": prog.num_clbits,
        "metadata": meta,
        "operations": ops_json,
    }
    validate_bhr_json(doc)
    return doc


def dump_bhr_json(prog: BohrProgram, indent: int = 2) -> str:
    """Serialize `BohrProgram` to `.bhr.json` string."""
    return json.dumps(to_bhr_dict(prog), indent=indent)


def _normalize_bhr_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize shorthand/SDK `.bhr.json` dictionaries into canonical `fbm.bohr.ir/v1` format."""
    if not isinstance(raw, dict):
        return raw
    if "schema" in raw and "operations" in raw and "num_bits" in raw:
        return raw
    norm: dict[str, Any] = {
        "schema": raw.get("schema", "fbm.bohr.ir/v1"),
        "module": raw.get("module") or raw.get("module_name") or "bohr_module",
        "num_qubits": int(raw.get("num_qubits", 1)),
        "num_bits": int(raw.get("num_bits", raw.get("num_clbits", 0))),
    }
    if "metadata" in raw and isinstance(raw["metadata"], dict):
        norm["metadata"] = dict(raw["metadata"])
    raw_ops: list[Any] = list(raw.get("operations") or raw.get("ops") or [])
    norm_ops: list[dict[str, Any]] = []
    for op in raw_ops:
        if not isinstance(op, dict):
            continue
        nop: dict[str, Any] = {
            "op": op["op"],
            "qubits": list(op.get("qubits") or []),
            "in_tokens": list(op.get("in_tokens") or op.get("in_ssa") or []),
            "out_tokens": list(op.get("out_tokens") or op.get("out_ssa") or []),
        }
        bits = op.get("bits", op.get("clbits"))
        if bits:
            nop["bits"] = list(bits)
        params = op.get("params")
        if params:
            nop["params"] = list(params)
        if op.get("condition") is not None:
            nop["condition"] = op["condition"]
        if op.get("matrix") is not None:
            nop["matrix"] = op["matrix"]
        payload = op.get("payload") or op.get("metadata")
        if payload:
            nop["payload"] = dict(payload)
        norm_ops.append(nop)
    norm["operations"] = norm_ops
    return norm


def load_bhr_json(source: str | dict[str, Any]) -> BohrProgram:
    """Deserialize `.bhr.json` string or dict into a verified `BohrProgram`."""
    raw_data = json.loads(source) if isinstance(source, str) else source
    data = _normalize_bhr_dict(raw_data)
    validate_bhr_json(data)
    meta = dict(data.get("metadata") or {})
    global_phase = float(meta.pop("global_phase", 0.0))

    has_explicit_alloc = any(op["op"] == "alloc" for op in data["operations"])
    prog = BohrProgram(
        module_name=data["module"],
        num_qubits=0 if has_explicit_alloc else data["num_qubits"],
        num_clbits=data["num_bits"],
        global_phase=global_phase,
        metadata=meta,
    )
    if has_explicit_alloc:
        prog.num_qubits = data["num_qubits"]

    for item in data["operations"]:
        op_meta: dict[str, Any] = {}
        if item.get("condition") is not None:
            op_meta["condition"] = item["condition"]
        if item.get("matrix") is not None:
            op_meta["matrix"] = _decode_complex_matrix(item["matrix"])
        if item.get("payload") is not None:
            op_meta.update(item["payload"])

        b_op = BohrOp(
            op=item["op"],
            qubits=[int(q) for q in item["qubits"]],
            params=[float(p) for p in item.get("params", [])],
            in_ssa=[_canonical_token(t) for t in item["in_tokens"]],
            out_ssa=[_canonical_token(t) for t in item["out_tokens"]],
            clbits=[int(b) for b in item.get("bits", [])],
            metadata=op_meta,
        )
        prog.append_raw_ssa_op(b_op)

    prog.verify_linearity()
    return prog


def dump_bhr(prog: BohrProgram) -> str:
    """Serialize `BohrProgram` into human-readable `.bhr` Linear Quantum SSA text."""
    prog.verify_linearity()
    lines: list[str] = [
        f"module @{prog.module_name} (qubits={prog.num_qubits}, clbits={prog.num_clbits}, global_phase={prog.global_phase:.12g}) {{"
    ]
    for op in prog.topological_ops(include_alloc=True):
        if op.op == "alloc":
            q = op.qubits[0]
            out_t = _canonical_token(op.out_ssa[0])
            lines.append(f"  {out_t} = alloc q[{q}]")
            continue

        lhs_parts = [_canonical_token(t) for t in op.out_ssa] + [f"c[{b}]" for b in op.clbits]
        lhs = ", ".join(lhs_parts)
        rhs_tokens = ", ".join(_canonical_token(t) for t in op.in_ssa)
        if op.params:
            param_str = "(" + ", ".join(f"{p:.12g}" for p in op.params) + ")"
        else:
            param_str = ""

        meta_comment = ""
        if op.metadata:
            serializable_meta: dict[str, Any] = {}
            for k, v in op.metadata.items():
                if isinstance(v, np.ndarray):
                    serializable_meta[k] = _encode_complex_matrix(v)
                else:
                    serializable_meta[k] = v
            meta_comment = " // meta: " + json.dumps(serializable_meta, separators=(",", ":"))

        lines.append(f"  {lhs} = {op.op}{param_str} {rhs_tokens}{meta_comment}")
    lines.append("}")
    return "\n".join(lines) + "\n"


_HEADER_RE = re.compile(
    r"^module\s+@([A-Za-z0-9_.-]+)\s*\(\s*qubits\s*=\s*(\d+)\s*,\s*clbits\s*=\s*(\d+)(?:\s*,\s*global_phase\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?))?\s*\)\s*\{\s*$"
)
_ALLOC_RE = re.compile(r"^(%q\d+[:_]\d+)\s*=\s*alloc\s+q\[(\d+)\]\s*$")
_OP_RE = re.compile(
    r"^([^=]+)=\s*([A-Za-z0-9_]+)(?:\(([^)]*)\))?\s+(.+)$"
)


def load_bhr(text: str) -> BohrProgram:
    """Parse human-readable `.bhr` Linear Quantum SSA text into a verified `BohrProgram`."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Empty .bhr source")

    m_hdr = _HEADER_RE.match(lines[0])
    if not m_hdr:
        raise ValueError(f"Invalid .bhr module header: '{lines[0]}'")
    module_name = m_hdr.group(1)
    num_qubits = int(m_hdr.group(2))
    num_clbits = int(m_hdr.group(3))
    global_phase = float(m_hdr.group(4)) if m_hdr.group(4) is not None else 0.0

    prog = BohrProgram(
        module_name=module_name,
        num_qubits=0,
        num_clbits=num_clbits,
        global_phase=global_phase,
    )
    prog.num_qubits = num_qubits
    prog.dag.clear()
    prog._qubit_versions.clear()
    prog._wire_producer.clear()
    prog._wire_consumer.clear()

    has_alloc = False
    raw_ops: list[BohrOp] = []

    for line in lines[1:]:
        if line == "}":
            break
        meta: dict[str, Any] = {}
        if "// meta:" in line:
            code_part, meta_part = line.split("// meta:", 1)
            line = code_part.strip()
            raw_meta = json.loads(meta_part.strip())
            for k, v in raw_meta.items():
                if k == "matrix":
                    meta[k] = _decode_complex_matrix(v)
                else:
                    meta[k] = v
        elif "//" in line:
            line = line.split("//", 1)[0].strip()
        if not line:
            continue

        m_alloc = _ALLOC_RE.match(line)
        if m_alloc:
            has_alloc = True
            tok = _canonical_token(m_alloc.group(1))
            q = int(m_alloc.group(2))
            raw_ops.append(BohrOp(op="alloc", qubits=[q], in_ssa=[], out_ssa=[tok]))
            continue

        m_op = _OP_RE.match(line)
        if not m_op:
            raise ValueError(f"Invalid .bhr statement: '{line}'")
        lhs_str, op_name, params_str, rhs_str = m_op.groups()
        lhs_items = [x.strip() for x in lhs_str.split(",") if x.strip()]
        out_ssa: list[str] = []
        clbits: list[int] = []
        for item in lhs_items:
            if item.startswith("c[") and item.endswith("]"):
                clbits.append(int(item[2:-1]))
            else:
                out_ssa.append(_canonical_token(item))

        in_ssa = [_canonical_token(x.strip()) for x in rhs_str.split(",") if x.strip()]
        qubits = [QubitSSA.parse(t).qubit for t in in_ssa]
        params: list[float] = []
        if params_str and params_str.strip():
            params = [float(p.strip()) for p in params_str.split(",") if p.strip()]

        raw_ops.append(
            BohrOp(
                op=op_name.lower(),
                qubits=qubits,
                params=params,
                in_ssa=in_ssa,
                out_ssa=out_ssa,
                clbits=clbits,
                metadata=meta,
            )
        )

    if not has_alloc:
        for q in range(num_qubits):
            prog._allocate_initial_wire(q)

    for b_op in raw_ops:
        prog.append_raw_ssa_op(b_op)

    prog.verify_linearity()
    return prog


def parse_bhr_text(text: str, name: str | None = None) -> BohrProgram:
    """Parse `.bhr` text or `.bhr.json` text into a `BohrProgram`."""
    stripped = text.strip()
    if stripped.startswith("{"):
        prog = load_bhr_json(stripped)
    else:
        prog = load_bhr(stripped)
    if name:
        prog.module_name = name
    return prog


