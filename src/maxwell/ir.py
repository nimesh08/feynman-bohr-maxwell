"""Maxwell Physical Hardware-Bound ISA (.mxw and .mxw.json)."""

from __future__ import annotations

import copy
import json
import re
from typing import Any

import numpy as np

from bohr.ir import (
    NON_UNITARY_OPS,
    _decode_complex_matrix,
    apply_single_qubit_matrix,
    apply_two_qubit_matrix,
    gate_matrix_1q,
    gate_matrix_2q,
)


class MaxwellInst:
    """A single physical hardware instruction bound to physical qubits `$q`."""

    def __init__(
        self,
        op: str | None = None,
        qubits: list[int] | tuple[int, ...] = (),
        params: list[float] | tuple[float, ...] = (),
        bits: list[int] | tuple[int, ...] = (),
        condition: dict[str, int] | None = None,
        layer: int | None = None,
        payload: dict[str, Any] | None = None,
        *,
        gate: str | None = None,
        clbits: list[int] | tuple[int, ...] | None = None,
        condition_bit: int | None = None,
        condition_val: int = 1,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        resolved_op = op if op is not None else (gate if gate is not None else "nop")
        self.op: str = str(resolved_op).lower()
        self.qubits: list[int] = [int(q) for q in qubits]
        self.params: list[float] = [float(p) for p in params]
        raw_bits = clbits if clbits is not None else bits
        self.bits: list[int] = [int(b) for b in raw_bits]
        if condition is not None:
            self.condition_bit: int | None = int(condition["bit"])
            self.condition_val: int = int(condition.get("value", 1))
        else:
            self.condition_bit = int(condition_bit) if condition_bit is not None else None
            self.condition_val = int(condition_val)
        self.layer: int | None = int(layer) if layer is not None else None
        raw_meta = metadata if metadata is not None else payload
        self.metadata: dict[str, Any] = dict(raw_meta) if raw_meta else {}

    @property
    def gate(self) -> str:
        return self.op

    @gate.setter
    def gate(self, value: str) -> None:
        self.op = str(value).lower()

    @property
    def clbits(self) -> list[int]:
        return self.bits

    @clbits.setter
    def clbits(self, value: list[int] | tuple[int, ...]) -> None:
        self.bits = [int(b) for b in value]

    @property
    def condition(self) -> dict[str, int] | None:
        if self.condition_bit is None:
            return None
        return {"bit": int(self.condition_bit), "value": int(self.condition_val)}

    @condition.setter
    def condition(self, value: dict[str, int] | None) -> None:
        if value is None:
            self.condition_bit = None
            self.condition_val = 1
        else:
            self.condition_bit = int(value["bit"])
            self.condition_val = int(value.get("value", 1))

    @property
    def payload(self) -> dict[str, Any] | None:
        return self.metadata if self.metadata else None

    @payload.setter
    def payload(self, value: dict[str, Any] | None) -> None:
        self.metadata = dict(value) if value else {}

    def copy(self) -> MaxwellInst:
        return MaxwellInst(
            op=self.op,
            qubits=list(self.qubits),
            params=list(self.params),
            bits=list(self.bits),
            condition_bit=self.condition_bit,
            condition_val=self.condition_val,
            layer=self.layer,
            metadata=copy.deepcopy(self.metadata),
        )

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "op": self.op,
            "qubits": [int(q) for q in self.qubits],
        }
        if self.bits:
            d["bits"] = [int(b) for b in self.bits]
        if self.params:
            d["params"] = [float(p) for p in self.params]
        if self.condition is not None:
            d["condition"] = self.condition
        if self.layer is not None:
            d["layer"] = int(self.layer)
        if self.metadata:
            d["payload"] = copy.deepcopy(self.metadata)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MaxwellInst:
        return cls(
            op=data.get("op") or data.get("gate", "nop"),
            qubits=data.get("qubits", []),
            params=data.get("params", []),
            bits=data.get("bits") or data.get("clbits", []),
            condition=data.get("condition"),
            condition_bit=data.get("condition_bit"),
            condition_val=data.get("condition_val", 1),
            layer=data.get("layer"),
            payload=data.get("payload") or data.get("metadata"),
        )


def _normalize_layout_list(
    layout_in: list[int] | tuple[int, ...] | dict[Any, int] | None,
    num_qubits: int,
) -> list[int]:
    if layout_in is None:
        return list(range(num_qubits))
    if isinstance(layout_in, dict):
        if not layout_in:
            return list(range(num_qubits))
        int_map = {int(k): int(v) for k, v in layout_in.items()}
        return [int_map.get(i, i) for i in range(max(num_qubits, max(int_map.keys()) + 1))]
    lst = [int(x) for x in layout_in]
    return lst if lst else list(range(num_qubits))


def _normalize_post_select(
    ps_in: dict[Any, int] | list[tuple[int, int]] | None,
) -> dict[str, int]:
    if not ps_in:
        return {}
    if isinstance(ps_in, dict):
        return {str(k): int(v) for k, v in ps_in.items()}
    return {str(k): int(v) for k, v in ps_in}


class MaxwellProgram:
    """Physical QPU program in the Maxwell ISA."""

    def __init__(
        self,
        target_chip: str | None = None,
        module: str | None = None,
        num_qubits: int = 1,
        num_bits: int | None = None,
        layout: dict[int, int] | list[int] | None = None,
        final_layout: dict[int, int] | list[int] | None = None,
        relabel: dict[int, int] | None = None,
        virtual_z_frames: dict[int, float] | None = None,
        routed_swaps: int | None = None,
        global_phase: float = 0.0,
        extra_measurements: list[tuple[int, int]] | None = None,
        post_select: dict[str, int] | list[tuple[int, int]] | None = None,
        instructions: list[MaxwellInst] | None = None,
        metadata: dict[str, Any] | None = None,
        *,
        chip: str | None = None,
        name: str | None = None,
        num_clbits: int | None = None,
        initial_layout: list[int] | dict[int, int] | None = None,
        artifact_text: str = "",
        manifest: dict[str, Any] | None = None,
    ) -> None:
        self.target_chip: str = str(target_chip or chip or "ibm_fez")
        self.module: str = str(module or name or "main")
        self.num_qubits: int = max(1, int(num_qubits))
        resolved_bits = num_bits if num_bits is not None else (num_clbits if num_clbits is not None else 0)
        self.num_bits: int = int(resolved_bits)
        raw_init = initial_layout if initial_layout is not None else layout
        self.initial_layout: list[int] = _normalize_layout_list(raw_init, self.num_qubits)
        self.final_layout: list[int] = (
            _normalize_layout_list(final_layout, self.num_qubits)
            if final_layout is not None
            else list(self.initial_layout)
        )
        self.relabel: dict[int, int] = (
            {int(k): int(v) for k, v in relabel.items()}
            if relabel
            else {i: p for i, p in enumerate(self.final_layout)}
        )
        self.virtual_z_frames: dict[int, float] = (
            {int(k): float(v) for k, v in virtual_z_frames.items()} if virtual_z_frames else {}
        )
        self.metadata: dict[str, Any] = dict(metadata) if metadata else {}
        if routed_swaps is not None:
            self.routed_swaps: int = int(routed_swaps)
        else:
            self.routed_swaps = int(self.metadata.get("routed_swaps", 0))
        self.global_phase: float = float(global_phase)
        self.extra_measurements: list[tuple[int, int]] = (
            [(int(a), int(b)) for a, b in extra_measurements] if extra_measurements else []
        )
        self.post_select: dict[str, int] = _normalize_post_select(post_select)
        self.instructions: list[MaxwellInst] = list(instructions) if instructions else []
        self.artifact_text: str = str(artifact_text)
        self.manifest: dict[str, Any] = dict(manifest) if manifest else {}

    @property
    def chip(self) -> str:
        return self.target_chip

    @chip.setter
    def chip(self, value: str) -> None:
        self.target_chip = str(value)

    @property
    def name(self) -> str:
        return self.module

    @name.setter
    def name(self, value: str) -> None:
        self.module = str(value)

    @property
    def num_clbits(self) -> int:
        return self.num_bits

    @num_clbits.setter
    def num_clbits(self, value: int) -> None:
        self.num_bits = int(value)

    @property
    def layout(self) -> dict[int, int]:
        return {i: int(p) for i, p in enumerate(self.initial_layout)}

    @property
    def final_layout_map(self) -> dict[int, int]:
        return {i: int(p) for i, p in enumerate(self.final_layout)}

    @property
    def program(self) -> MaxwellProgram:
        return self

    @property
    def routing_swaps(self) -> int:
        return self.routed_swaps

    @property
    def dialect(self) -> str:
        return str(self.manifest.get("dialect", ""))

    @property
    def unitary_fidelity(self) -> float | None:
        val = self.metadata.get("unitary_fidelity")
        if val is not None:
            return float(val)
        metrics = self.manifest.get("metrics") or {}
        if "unitary_fidelity" in metrics and metrics["unitary_fidelity"] is not None:
            return float(metrics["unitary_fidelity"])
        return None

    def copy(self) -> MaxwellProgram:
        return MaxwellProgram(
            target_chip=self.target_chip,
            module=self.module,
            num_qubits=self.num_qubits,
            num_bits=self.num_bits,
            initial_layout=list(self.initial_layout),
            final_layout=list(self.final_layout),
            relabel=dict(self.relabel),
            virtual_z_frames=dict(self.virtual_z_frames),
            routed_swaps=self.routed_swaps,
            global_phase=self.global_phase,
            extra_measurements=list(self.extra_measurements),
            post_select=dict(self.post_select),
            instructions=[inst.copy() for inst in self.instructions],
            metadata=copy.deepcopy(self.metadata),
            artifact_text=self.artifact_text,
            manifest=copy.deepcopy(self.manifest),
        )

    def assign_layers(self) -> int:
        """Assign ASAP parallel execution layer indices to every instruction and return circuit depth."""
        wire_layer: dict[int, int] = {}
        max_layer = 0
        for inst in self.instructions:
            if inst.op == "barrier":
                cur = max((wire_layer.get(q, 0) for q in inst.qubits), default=0)
                inst.layer = cur
                for q in inst.qubits:
                    wire_layer[q] = cur
                continue
            cur = max((wire_layer.get(q, 0) for q in inst.qubits), default=0)
            inst.layer = cur
            nxt = cur + 1
            for q in inst.qubits:
                wire_layer[q] = nxt
            if nxt > max_layer:
                max_layer = nxt
        return max_layer

    def to_mxw_text(self) -> str:
        return dump_mxw(self)

    @classmethod
    def from_mxw_text(cls, text: str) -> MaxwellProgram:
        return load_mxw(text)

    def to_dict(self) -> dict[str, Any]:
        return to_mxw_dict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MaxwellProgram:
        return load_mxw_json(data)

    def to_json(self, indent: int = 2) -> str:
        return dump_mxw_json(self, indent=indent)

    @classmethod
    def from_json(cls, text: str) -> MaxwellProgram:
        return load_mxw_json(text)


def maxwell_gate_matrix_1q(op: str, params: list[float]) -> np.ndarray:
    name = op.lower()
    if name == "vz":
        return gate_matrix_1q("rz", params)
    if name == "u1q":
        return gate_matrix_1q("prx", params)
    return gate_matrix_1q(name, params)


def maxwell_gate_matrix_2q(op: str, params: list[float]) -> np.ndarray:
    return gate_matrix_2q(op.lower(), params)


def simulate_maxwell_unitary(prog: MaxwellProgram, max_qubits: int = 10) -> np.ndarray:
    """
    Compute the exact 2^N x 2^N unitary matrix of `prog` in the logical qubit basis,
    mapping inputs through `prog.initial_layout` and outputs through `prog.final_layout`.
    """
    layout_map = prog.layout
    final_map_raw = prog.final_layout_map
    logical_qubits = sorted(layout_map.keys()) if layout_map else list(range(prog.num_qubits))
    n_log = len(logical_qubits)
    if n_log > max_qubits:
        raise ValueError(f"Logical qubit count {n_log} exceeds max_qubits={max_qubits}")

    phys_set: set[int] = set(layout_map.values()) | set(final_map_raw.values())
    for inst in prog.instructions:
        phys_set.update(inst.qubits)
    if not phys_set:
        phys_set = set(range(n_log))
    phys_list = sorted(phys_set)
    n_phys = len(phys_list)
    if n_phys > max_qubits:
        raise ValueError(f"Active physical qubit count {n_phys} exceeds max_qubits={max_qubits}")

    phys_to_compact = {p: idx for idx, p in enumerate(phys_list)}
    dim_phys = 1 << n_phys
    u_phys = np.eye(dim_phys, dtype=np.complex128) * np.exp(1.0j * prog.global_phase)

    for inst in prog.instructions:
        name = inst.op.lower()
        if name == "measure":
            if inst.payload and "absorbed_pre_measure_unitary" in inst.payload:
                m1 = _decode_complex_matrix(inst.payload["absorbed_pre_measure_unitary"])
                c_q = phys_to_compact[inst.qubits[0]]
                u_phys = apply_single_qubit_matrix(u_phys, m1, c_q, n_phys)
            continue
        if name in NON_UNITARY_OPS:
            continue
        if len(inst.qubits) == 1:
            m1 = maxwell_gate_matrix_1q(name, inst.params)
            c_q = phys_to_compact[inst.qubits[0]]
            u_phys = apply_single_qubit_matrix(u_phys, m1, c_q, n_phys)
        elif len(inst.qubits) == 2:
            m2 = maxwell_gate_matrix_2q(name, inst.params)
            c0 = phys_to_compact[inst.qubits[0]]
            c1 = phys_to_compact[inst.qubits[1]]
            u_phys = apply_two_qubit_matrix(u_phys, m2, c0, c1, n_phys)

    # Apply any residual virtual_z_frames stored on the program
    for p_q, frame_angle in prog.virtual_z_frames.items():
        if p_q in phys_to_compact and abs(frame_angle) > 1e-12:
            m_vz = gate_matrix_1q("rz", [frame_angle])
            u_phys = apply_single_qubit_matrix(u_phys, m_vz, phys_to_compact[p_q], n_phys)

    # Project/permute from physical Hilbert space to logical Hilbert space (2^n_log x 2^n_log)
    init_map = {lq: phys_to_compact[layout_map.get(lq, lq)] for lq in logical_qubits}
    final_map = {lq: phys_to_compact[final_map_raw.get(lq, layout_map.get(lq, lq))] for lq in logical_qubits}

    dim_log = 1 << n_log
    in_indices = np.zeros(dim_log, dtype=np.int64)
    out_indices = np.zeros(dim_log, dtype=np.int64)

    for log_state in range(dim_log):
        p_in = 0
        p_out = 0
        for bit_pos, lq in enumerate(logical_qubits):
            bit_val = (log_state >> (n_log - 1 - bit_pos)) & 1
            if bit_val:
                c_in = init_map[lq]
                c_out = final_map[lq]
                p_in |= 1 << (n_phys - 1 - c_in)
                p_out |= 1 << (n_phys - 1 - c_out)
        in_indices[log_state] = p_in
        out_indices[log_state] = p_out

    return np.asarray(u_phys[np.ix_(out_indices, in_indices)], dtype=np.complex128)


def validate_mxw_json(data: dict[str, Any]) -> None:
    """Validate a `.mxw.json` dictionary against `schemas/maxwell_isa.schema.json`."""
    if not isinstance(data, dict):
        raise ValueError("Maxwell JSON root must be an object")
    required = {
        "schema",
        "target_chip",
        "num_qubits",
        "num_bits",
        "layout",
        "final_layout",
        "instructions",
    }
    missing = required - set(data.keys())
    if missing:
        raise ValueError(f"Maxwell JSON missing required keys: {sorted(missing)}")
    allowed = required | {
        "module",
        "relabel",
        "virtual_z_frames",
        "routed_swaps",
        "global_phase",
        "post_select",
        "extra_measurements",
    }
    extra = set(data.keys()) - allowed
    if extra:
        raise ValueError(f"Maxwell JSON has unexpected keys: {sorted(extra)}")
    if data["schema"] != "fbm.maxwell.isa/v1":
        raise ValueError(f"Invalid Maxwell schema '{data['schema']}'")
    if not isinstance(data["target_chip"], str) or not data["target_chip"]:
        raise ValueError("'target_chip' must be a non-empty string")
    if not isinstance(data["num_qubits"], int) or data["num_qubits"] < 1:
        raise ValueError("'num_qubits' must be an integer >= 1")
    if not isinstance(data["num_bits"], int) or data["num_bits"] < 0:
        raise ValueError("'num_bits' must be an integer >= 0")

    allowed_inst = {"op", "qubits", "bits", "params", "condition", "layer", "payload"}
    for idx, inst in enumerate(data["instructions"]):
        if not isinstance(inst, dict):
            raise ValueError(f"Instruction {idx} must be an object")
        if "op" not in inst or "qubits" not in inst:
            raise ValueError(f"Instruction {idx} missing 'op' or 'qubits'")
        extra_i = set(inst.keys()) - allowed_inst
        if extra_i:
            raise ValueError(f"Instruction {idx} has unexpected fields: {sorted(extra_i)}")


def to_mxw_dict(prog: MaxwellProgram) -> dict[str, Any]:
    """Convert `MaxwellProgram` to a schema-compliant `.mxw.json` dictionary."""
    inst_list = [inst.to_dict() for inst in prog.instructions]
    doc: dict[str, Any] = {
        "schema": "fbm.maxwell.isa/v1",
        "target_chip": prog.target_chip,
        "module": prog.module,
        "num_qubits": max(1, prog.num_qubits),
        "num_bits": prog.num_bits,
        "layout": {str(k): int(v) for k, v in prog.layout.items()},
        "final_layout": {str(k): int(v) for k, v in prog.final_layout_map.items()},
        "relabel": {str(k): int(v) for k, v in prog.relabel.items()},
        "virtual_z_frames": {str(k): float(v) for k, v in prog.virtual_z_frames.items()},
        "routed_swaps": int(prog.routed_swaps),
        "instructions": inst_list,
    }
    if prog.post_select:
        doc["post_select"] = [
            [int(k), int(v)] for k, v in sorted(prog.post_select.items(), key=lambda x: int(x[0]))
        ]
    validate_mxw_json(doc)
    return doc


def dump_mxw_json(prog: MaxwellProgram, indent: int = 2) -> str:
    return json.dumps(to_mxw_dict(prog), indent=indent)


def load_mxw_json(source: str | dict[str, Any]) -> MaxwellProgram:
    data = json.loads(source) if isinstance(source, str) else source
    validate_mxw_json(data)
    insts = [MaxwellInst.from_dict(item) for item in data["instructions"]]
    return MaxwellProgram(
        target_chip=data["target_chip"],
        module=data.get("module", "main"),
        num_qubits=int(data["num_qubits"]),
        num_bits=int(data["num_bits"]),
        layout={int(k): int(v) for k, v in data["layout"].items()},
        final_layout={int(k): int(v) for k, v in data["final_layout"].items()},
        relabel={int(k): int(v) for k, v in data.get("relabel", {}).items()},
        virtual_z_frames={int(k): float(v) for k, v in data.get("virtual_z_frames", {}).items()},
        routed_swaps=int(data.get("routed_swaps", 0)),
        post_select=data.get("post_select"),
        instructions=insts,
    )


def dump_mxw(prog: MaxwellProgram) -> str:
    """Serialize `MaxwellProgram` to human-readable `.mxw` physical assembly."""
    layout_str = ", ".join(f"{k}->${v}" for k, v in sorted(prog.layout.items()))
    final_str = ", ".join(f"{k}->${v}" for k, v in sorted(prog.final_layout_map.items()))
    lines = [
        f".target {prog.target_chip}",
        f".module {prog.module}",
        f".qubits {prog.num_qubits}",
        f".bits {prog.num_bits}",
        f".layout {layout_str}",
        f".final_layout {final_str}",
        f".routed_swaps {prog.routed_swaps}",
        f".global_phase {prog.global_phase:.12g}",
    ]
    if prog.relabel:
        rel_str = ", ".join(f"${k}->${v}" for k, v in sorted(prog.relabel.items()))
        lines.append(f".relabel {rel_str}")
    if prog.virtual_z_frames:
        vz_str = ", ".join(f"${k}:{v:.12g}" for k, v in sorted(prog.virtual_z_frames.items()))
        lines.append(f".virtual_z_frames {vz_str}")
    if prog.post_select:
        ps_items = sorted(prog.post_select.items(), key=lambda kv: int(kv[0]))
        ps_str = ", ".join(f"c[{b}]=={v}" for b, v in ps_items)
        lines.append(f".post_select {ps_str}")
    lines.append("")

    for inst in prog.instructions:
        q_str = ", ".join(f"${q}" for q in inst.qubits)
        p_str = "(" + ", ".join(f"{p:.12g}" for p in inst.params) + ")" if inst.params else ""
        cond_str = (
            f"if (c[{inst.condition['bit']}] == {inst.condition['value']}) "
            if inst.condition is not None
            else ""
        )
        layer_str = f" @layer({inst.layer})" if inst.layer is not None else ""
        payload_str = (
            f" // payload: {json.dumps(inst.payload, separators=(',', ':'))}"
            if inst.payload
            else ""
        )
        if inst.op == "measure" and inst.bits:
            b_str = ", ".join(f"c[{b}]" for b in inst.bits)
            lines.append(f"{cond_str}measure {q_str} -> {b_str}{layer_str}{payload_str}")
        else:
            lines.append(f"{cond_str}{inst.op}{p_str} {q_str}{layer_str}{payload_str}")

    return "\n".join(lines) + "\n"


def load_mxw(text: str) -> MaxwellProgram:
    """Parse human-readable `.mxw` physical assembly into `MaxwellProgram`."""
    target_chip = "unknown"
    module = "main"
    num_qubits = 1
    num_bits = 0
    layout: dict[int, int] = {}
    final_layout: dict[int, int] = {}
    relabel: dict[int, int] = {}
    vz_frames: dict[int, float] = {}
    post_select: dict[str, int] = {}
    routed_swaps = 0
    global_phase = 0.0
    insts: list[MaxwellInst] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        payload: dict[str, Any] | None = None
        if "// payload:" in line:
            line, p_part = line.split("// payload:", 1)
            line = line.strip()
            payload = json.loads(p_part.strip())
        elif "//" in line:
            line = line.split("//", 1)[0].strip()
        if not line:
            continue

        if line.startswith("."):
            parts = line.split(None, 1)
            directive = parts[0]
            arg = parts[1].strip() if len(parts) > 1 else ""
            if directive == ".target":
                target_chip = arg
            elif directive == ".module":
                module = arg
            elif directive == ".qubits":
                num_qubits = int(arg)
            elif directive == ".bits":
                num_bits = int(arg)
            elif directive == ".routed_swaps":
                routed_swaps = int(arg)
            elif directive == ".global_phase":
                global_phase = float(arg)
            elif directive in (".layout", ".final_layout"):
                target_map = layout if directive == ".layout" else final_layout
                for item in arg.split(","):
                    item = item.strip()
                    if "->" in item:
                        l_s, p_s = item.split("->", 1)
                        target_map[int(l_s.strip())] = int(p_s.strip().lstrip("$"))
            elif directive == ".relabel":
                for item in arg.split(","):
                    item = item.strip()
                    if "->" in item:
                        l_s, p_s = item.split("->", 1)
                        relabel[int(l_s.strip().lstrip("$"))] = int(p_s.strip().lstrip("$"))
            elif directive == ".virtual_z_frames":
                for item in arg.split(","):
                    item = item.strip()
                    if ":" in item:
                        p_s, a_s = item.split(":", 1)
                        vz_frames[int(p_s.strip().lstrip("$"))] = float(a_s.strip())
            elif directive == ".post_select":
                for item in arg.split(","):
                    item = item.strip()
                    m_ps = re.match(r"c\[(\d+)\]\s*==\s*(\d+)", item)
                    if m_ps:
                        post_select[str(int(m_ps.group(1)))] = int(m_ps.group(2))
            continue

        condition: dict[str, int] | None = None
        m_cond = re.match(r"^if\s*\(\s*c\[(\d+)\]\s*==\s*(\d+)\s*\)\s*(.+)$", line)
        if m_cond:
            condition = {"bit": int(m_cond.group(1)), "value": int(m_cond.group(2))}
            line = m_cond.group(3).strip()

        layer: int | None = None
        m_layer = re.search(r"@layer\((\d+)\)", line)
        if m_layer:
            layer = int(m_layer.group(1))
            line = (line[: m_layer.start()] + line[m_layer.end() :]).strip()

        if line.startswith("measure "):
            m_meas = re.match(r"^measure\s+(.+?)\s*->\s*(.+)$", line)
            if not m_meas:
                raise ValueError(f"Invalid .mxw measure line: '{raw_line}'")
            qs = [int(x.strip().lstrip("$")) for x in m_meas.group(1).split(",") if x.strip()]
            bs = [
                int(re.sub(r"[^0-9]", "", x.strip()))
                for x in m_meas.group(2).split(",")
                if x.strip()
            ]
            insts.append(
                MaxwellInst(
                    op="measure",
                    qubits=qs,
                    bits=bs,
                    condition=condition,
                    layer=layer,
                    payload=payload,
                )
            )
            continue

        m_inst = re.match(r"^([A-Za-z0-9_]+)(?:\(([^)]*)\))?\s*(.*)$", line)
        if not m_inst:
            raise ValueError(f"Invalid .mxw instruction: '{raw_line}'")
        op_name, params_s, qubits_s = m_inst.groups()
        params = [float(p.strip()) for p in (params_s or "").split(",") if p.strip()]
        qubits = [int(q.strip().lstrip("$")) for q in (qubits_s or "").split(",") if q.strip()]
        insts.append(
            MaxwellInst(
                op=op_name.lower(),
                qubits=qubits,
                params=params,
                condition=condition,
                layer=layer,
                payload=payload,
            )
        )

    if not final_layout and layout:
        final_layout = dict(layout)

    return MaxwellProgram(
        target_chip=target_chip,
        module=module,
        num_qubits=num_qubits,
        num_bits=num_bits,
        layout=layout,
        final_layout=final_layout,
        relabel=relabel,
        virtual_z_frames=vz_frames,
        post_select=post_select,
        routed_swaps=routed_swaps,
        global_phase=global_phase,
        instructions=insts,
    )
