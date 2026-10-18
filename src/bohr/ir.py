"""Bohr Linear Quantum SSA IR backed by rustworkx.PyDAG."""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import rustworkx as rx


class LinearityError(ValueError):
    """Raised when the Bohr SSA linearity invariant (in_degree <= 1, out_degree <= 1 per wire) is violated."""


class QubitId(int):
    """An integer qubit index that also exposes `.index`, `.qubit`, and `.version`."""

    @property
    def index(self) -> int:
        return int(self)

    @property
    def qubit(self) -> int:
        return int(self)

    @property
    def version(self) -> int:
        return 0


QubitIdx = QubitId



class QubitSSA:
    """An immutable SSA quantum value `%q_{qubit}:{version}`."""

    qubit: int
    version: int

    def __init__(
        self,
        qubit: int | None = None,
        version: int = 0,
        *,
        index: int | None = None,
    ) -> None:
        q = index if qubit is None else qubit
        if q is None:
            raise ValueError("QubitSSA requires 'qubit' or 'index'")
        object.__setattr__(self, "qubit", int(q))
        object.__setattr__(self, "version", int(version))

    @property
    def index(self) -> int:
        return self.qubit

    def __int__(self) -> int:
        return self.qubit

    def __eq__(self, other: object) -> bool:
        if isinstance(other, QubitSSA):
            return self.qubit == other.qubit and self.version == other.version
        if isinstance(other, int):
            return self.qubit == int(other)
        return False

    def __hash__(self) -> int:
        return hash((self.qubit, self.version))

    def __repr__(self) -> str:
        return f"QubitSSA(qubit={self.qubit}, version={self.version})"

    def __str__(self) -> str:
        return f"%q{self.qubit}_{self.version}"

    @classmethod
    def parse(cls, token: str) -> QubitSSA:
        s = token.strip()
        if s.startswith("%q"):
            s = s[2:]
        elif s.startswith("q"):
            s = s[1:]
        if ":" in s:
            parts = s.split(":")
        elif "_" in s:
            parts = s.split("_")
        else:
            raise ValueError(f"Invalid SSA token '{token}'; expected '%q<idx>_<ver>' or '%q<idx>:<ver>'")
        if len(parts) != 2:
            raise ValueError(f"Invalid SSA token '{token}'; expected '%q<idx>_<ver>'")
        return cls(qubit=int(parts[0]), version=int(parts[1]))


class BohrOp:
    """A single operation node in the Bohr Linear Quantum SSA DAG."""

    def __init__(
        self,
        op: str | None = None,
        qubits: Sequence[int | QubitSSA] = (),
        params: Sequence[float] | None = None,
        in_ssa: Sequence[str] | None = None,
        out_ssa: Sequence[str] | None = None,
        clbits: Sequence[int] | None = None,
        metadata: dict[str, Any] | None = None,
        *,
        gate: str | None = None,
        condition_bit: int | None = None,
        condition_val: int = 1,
        unitary_matrix: np.ndarray | None = None,
    ) -> None:
        op_name = gate if op is None else op
        if op_name is None:
            raise ValueError("BohrOp requires 'op' or 'gate'")
        self.op: str = str(op_name).lower()
        self.qubits: list[QubitId] = [
            QubitId(q.index if hasattr(q, "index") else int(q)) for q in qubits
        ]
        self.params: list[float] = [float(p) for p in (params or ())]
        self.in_ssa: list[str] = list(in_ssa or [])
        self.out_ssa: list[str] = list(out_ssa or [])
        self.clbits: list[int] = [int(c) for c in (clbits or ())]
        self.metadata: dict[str, Any] = dict(metadata) if metadata else {}
        if condition_bit is not None:
            self.metadata["condition"] = {"bit": int(condition_bit), "value": int(condition_val)}
        if unitary_matrix is not None:
            self.metadata["matrix"] = unitary_matrix

    @property
    def gate(self) -> str:
        return self.op

    @gate.setter
    def gate(self, value: str) -> None:
        self.op = str(value).lower()

    @property
    def condition_bit(self) -> int | None:
        cond = self.metadata.get("condition")
        if isinstance(cond, dict) and "bit" in cond:
            return int(cond["bit"])
        return None

    @property
    def condition_val(self) -> int:
        cond = self.metadata.get("condition")
        if isinstance(cond, dict) and "value" in cond:
            return int(cond["value"])
        return 1

    @property
    def unitary_matrix(self) -> np.ndarray | None:
        mat = self.metadata.get("matrix")
        if mat is None:
            return None
        if isinstance(mat, np.ndarray):
            return mat.astype(np.complex128)
        return _decode_complex_matrix(mat)

    def copy(self) -> BohrOp:
        return BohrOp(
            op=self.op,
            qubits=list(self.qubits),
            params=list(self.params),
            in_ssa=list(self.in_ssa),
            out_ssa=list(self.out_ssa),
            clbits=list(self.clbits),
            metadata=copy.deepcopy(self.metadata),
        )


ONE_QUBIT_GATES = {
    "id",
    "x",
    "y",
    "z",
    "h",
    "s",
    "sdg",
    "t",
    "tdg",
    "sx",
    "sxdg",
    "rx",
    "ry",
    "rz",
    "vz",
    "p",
    "u1",
    "u2",
    "u3",
    "u",
    "prx",
    "u1q",
    "r",
    "phased_xz",
    "gpi",
    "gpi2",
    "unitary1q",
}

TWO_QUBIT_GATES = {
    "cx",
    "cz",
    "cy",
    "ch",
    "swap",
    "iswap",
    "iswap_dg",
    "sqrt_iswap",
    "sqrt_iswap_dg",
    "syc",
    "ecr",
    "sqrt_swap",
    "sqrt_swap_dg",
    "zz",
    "rzz",
    "rxx",
    "ryy",
    "ms",
    "cp",
    "crz",
    "crx",
    "cry",
    "su4",
}

NON_UNITARY_OPS = {
    "alloc",
    "measure",
    "reset",
    "barrier",
    "ising_minimize",
    "rydberg_evolve",
}


def gate_matrix_1q(op_name: str, params: list[float] | tuple[float, ...] = (), metadata: dict[str, Any] | np.ndarray | None = None) -> np.ndarray:
    """Return the exact 2x2 unitary matrix for a 1-qubit gate."""
    name = op_name.lower()
    if name == "id":
        return np.eye(2, dtype=np.complex128)
    if name == "x":
        return np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    if name == "y":
        return np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    if name == "z":
        return np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    if name == "h":
        s2 = 1.0 / math.sqrt(2.0)
        return np.array([[s2, s2], [s2, -s2]], dtype=np.complex128)
    if name == "s":
        return np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=np.complex128)
    if name == "sdg":
        return np.array([[1.0, 0.0], [0.0, -1.0j]], dtype=np.complex128)
    if name == "t":
        return np.array([[1.0, 0.0], [0.0, np.exp(1.0j * math.pi / 4.0)]], dtype=np.complex128)
    if name == "tdg":
        return np.array([[1.0, 0.0], [0.0, np.exp(-1.0j * math.pi / 4.0)]], dtype=np.complex128)
    if name == "sx":
        return 0.5 * np.array([[1.0 + 1.0j, 1.0 - 1.0j], [1.0 - 1.0j, 1.0 + 1.0j]], dtype=np.complex128)
    if name == "sxdg":
        return 0.5 * np.array([[1.0 - 1.0j, 1.0 + 1.0j], [1.0 + 1.0j, 1.0 - 1.0j]], dtype=np.complex128)
    if name == "rx":
        theta = float(params[0])
        c = math.cos(theta / 2.0)
        s = math.sin(theta / 2.0)
        return np.array([[c, -1.0j * s], [-1.0j * s, c]], dtype=np.complex128)
    if name == "ry":
        theta = float(params[0])
        c = math.cos(theta / 2.0)
        s = math.sin(theta / 2.0)
        return np.array([[c, -s], [s, c]], dtype=np.complex128)
    if name in ("rz", "vz"):
        theta = float(params[0])
        return np.array(
            [[np.exp(-0.5j * theta), 0.0], [0.0, np.exp(0.5j * theta)]],
            dtype=np.complex128,
        )
    if name in ("p", "u1"):
        theta = float(params[0])
        return np.array([[1.0, 0.0], [0.0, np.exp(1.0j * theta)]], dtype=np.complex128)
    if name == "u2":
        phi, lam = float(params[0]), float(params[1])
        s2 = 1.0 / math.sqrt(2.0)
        return s2 * np.array(
            [
                [1.0, -np.exp(1.0j * lam)],
                [np.exp(1.0j * phi), np.exp(1.0j * (phi + lam))],
            ],
            dtype=np.complex128,
        )
    if name in ("u3", "u"):
        theta, phi, lam = float(params[0]), float(params[1]), float(params[2])
        c = math.cos(theta / 2.0)
        s = math.sin(theta / 2.0)
        return np.array(
            [
                [c, -np.exp(1.0j * lam) * s],
                [np.exp(1.0j * phi) * s, np.exp(1.0j * (phi + lam)) * c],
            ],
            dtype=np.complex128,
        )
    if name in ("prx", "u1q", "r"):
        theta = float(params[0])
        phi = float(params[1]) if len(params) > 1 else 0.0
        c = math.cos(theta / 2.0)
        s = math.sin(theta / 2.0)
        return np.array(
            [
                [c, -1.0j * np.exp(-1.0j * phi) * s],
                [-1.0j * np.exp(1.0j * phi) * s, c],
            ],
            dtype=np.complex128,
        )
    if name == "phased_xz":
        x_rad = float(params[0])
        z_rad = float(params[1]) if len(params) > 1 else 0.0
        axis_phi = float(params[2]) if len(params) > 2 else 0.0
        # PhasedXZ(x_rad, z_rad, axis_phi) = Rz(z_rad) @ PRX(x_rad, axis_phi)
        return np.asarray(
            gate_matrix_1q("rz", [z_rad]) @ gate_matrix_1q("prx", [x_rad, axis_phi]),
            dtype=np.complex128,
        )
    if name == "gpi":
        phi = float(params[0])
        return np.array(
            [[0.0, np.exp(-1.0j * phi)], [np.exp(1.0j * phi), 0.0]],
            dtype=np.complex128,
        )
    if name == "gpi2":
        phi = float(params[0])
        s2 = 1.0 / math.sqrt(2.0)
        return s2 * np.array(
            [[1.0, -1.0j * np.exp(-1.0j * phi)], [-1.0j * np.exp(1.0j * phi), 1.0]],
            dtype=np.complex128,
        )
    if name == "unitary1q":
        if isinstance(metadata, np.ndarray):
            return metadata.astype(np.complex128)
        if isinstance(metadata, dict) and "matrix" in metadata:
            mat = metadata["matrix"]
            if isinstance(mat, np.ndarray):
                return mat.astype(np.complex128)
            # Reconstruct from [[re, im], ...]
            return _decode_complex_matrix(mat)
        if len(params) >= 3:
            gp = float(params[3]) if len(params) > 3 else 0.0
            return np.asarray(
                np.exp(1.0j * gp) * gate_matrix_1q("u3", params[:3]),
                dtype=np.complex128,
            )
    raise ValueError(f"Unknown 1Q gate: {op_name}")


def gate_matrix_2q(
    op_name: str,
    params: Sequence[float] = (),
    metadata: dict[str, Any] | np.ndarray | None = None,
) -> np.ndarray:
    """Return the exact 4x4 unitary matrix for a 2-qubit gate (big-endian |q0 q1>)."""
    name = op_name.lower()
    if name == "cx":
        return np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 0, 1],
                [0, 0, 1, 0],
            ],
            dtype=np.complex128,
        )
    if name == "cz":
        return np.diag([1.0, 1.0, 1.0, -1.0]).astype(np.complex128)
    if name == "cy":
        return np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 0, -1j],
                [0, 0, 1j, 0],
            ],
            dtype=np.complex128,
        )
    if name == "ch":
        s2 = 1.0 / math.sqrt(2.0)
        return np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, s2, s2],
                [0, 0, s2, -s2],
            ],
            dtype=np.complex128,
        )
    if name == "swap":
        return np.array(
            [
                [1, 0, 0, 0],
                [0, 0, 1, 0],
                [0, 1, 0, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.complex128,
        )
    if name == "iswap":
        return np.array(
            [
                [1, 0, 0, 0],
                [0, 0, 1j, 0],
                [0, 1j, 0, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.complex128,
        )
    if name == "iswap_dg":
        return np.array(
            [
                [1, 0, 0, 0],
                [0, 0, -1j, 0],
                [0, -1j, 0, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.complex128,
        )
    if name == "sqrt_iswap":
        s2 = 1.0 / math.sqrt(2.0)
        return np.array(
            [
                [1, 0, 0, 0],
                [0, s2, 1j * s2, 0],
                [0, 1j * s2, s2, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.complex128,
        )
    if name == "sqrt_iswap_dg":
        s2 = 1.0 / math.sqrt(2.0)
        return np.array(
            [
                [1, 0, 0, 0],
                [0, s2, -1j * s2, 0],
                [0, -1j * s2, s2, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.complex128,
        )
    if name == "syc":
        return np.array(
            [
                [1, 0, 0, 0],
                [0, 0, -1j, 0],
                [0, -1j, 0, 0],
                [0, 0, 0, np.exp(-1j * math.pi / 6.0)],
            ],
            dtype=np.complex128,
        )
    if name == "ecr":
        s2 = 1.0 / math.sqrt(2.0)
        return s2 * np.array(
            [
                [0, 0, 1, 1j],
                [0, 0, 1j, 1],
                [1, -1j, 0, 0],
                [-1j, 1, 0, 0],
            ],
            dtype=np.complex128,
        )
    if name == "sqrt_swap":
        return np.array(
            [
                [1, 0, 0, 0],
                [0, 0.5 * (1 + 1j), 0.5 * (1 - 1j), 0],
                [0, 0.5 * (1 - 1j), 0.5 * (1 + 1j), 0],
                [0, 0, 0, 1],
            ],
            dtype=np.complex128,
        )
    if name == "sqrt_swap_dg":
        return np.array(
            [
                [1, 0, 0, 0],
                [0, 0.5 * (1 - 1j), 0.5 * (1 + 1j), 0],
                [0, 0.5 * (1 + 1j), 0.5 * (1 - 1j), 0],
                [0, 0, 0, 1],
            ],
            dtype=np.complex128,
        )
    if name in ("rzz", "zz"):
        theta = float(params[0]) if len(params) > 0 else (math.pi / 2.0)
        e_m = np.exp(-0.5j * theta)
        e_p = np.exp(0.5j * theta)
        return np.diag([e_m, e_p, e_p, e_m]).astype(np.complex128)
    if name in ("rxx", "ms"):
        theta = float(params[0]) if len(params) > 0 else (math.pi / 2.0)
        c = math.cos(theta / 2.0)
        s = -1.0j * math.sin(theta / 2.0)
        return np.array(
            [
                [c, 0, 0, s],
                [0, c, s, 0],
                [0, s, c, 0],
                [s, 0, 0, c],
            ],
            dtype=np.complex128,
        )
    if name == "ryy":
        theta = float(params[0]) if len(params) > 0 else (math.pi / 2.0)
        c = math.cos(theta / 2.0)
        s = 1.0j * math.sin(theta / 2.0)
        return np.array(
            [
                [c, 0, 0, s],
                [0, c, -s, 0],
                [0, -s, c, 0],
                [s, 0, 0, c],
            ],
            dtype=np.complex128,
        )
    if name == "cp":
        theta = float(params[0])
        return np.diag([1.0, 1.0, 1.0, np.exp(1.0j * theta)]).astype(np.complex128)
    if name == "crz":
        theta = float(params[0])
        return np.diag([1.0, 1.0, np.exp(-0.5j * theta), np.exp(0.5j * theta)]).astype(np.complex128)
    if name == "crx":
        theta = float(params[0])
        r = gate_matrix_1q("rx", [theta])
        mat = np.eye(4, dtype=np.complex128)
        mat[2:, 2:] = r
        return mat
    if name == "cry":
        theta = float(params[0])
        r = gate_matrix_1q("ry", [theta])
        mat = np.eye(4, dtype=np.complex128)
        mat[2:, 2:] = r
        return mat
    if name == "su4":
        if isinstance(metadata, np.ndarray):
            return metadata.astype(np.complex128)
        if isinstance(metadata, dict) and "matrix" in metadata:
            mat = metadata["matrix"]
            if isinstance(mat, np.ndarray):
                return mat.astype(np.complex128)
            return _decode_complex_matrix(mat)
        if len(params) == 32:
            arr = np.array(params, dtype=np.float64).reshape(16, 2)
            return (arr[:, 0] + 1.0j * arr[:, 1]).reshape(4, 4)
    raise ValueError(f"Unknown 2Q gate: {op_name}")


def _encode_complex_matrix(mat: np.ndarray) -> list[list[list[float]]]:
    rows: list[list[list[float]]] = []
    for r in range(mat.shape[0]):
        row: list[list[float]] = []
        for c in range(mat.shape[1]):
            val = complex(mat[r, c])
            row.append([float(val.real), float(val.imag)])
        rows.append(row)
    return rows


def _decode_complex_matrix(encoded: Any) -> np.ndarray:
    arr = np.array(encoded, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[-1] == 2:
        return (arr[..., 0] + 1.0j * arr[..., 1]).astype(np.complex128)
    return np.asarray(encoded, dtype=np.complex128)


class BohrProgram:
    """
    Linear Quantum SSA Intermediate Representation backed by `rustworkx.PyDAG`.

    Every quantum wire `%q_i:v` is produced by at most 1 node (`in_degree <= 1` per wire)
    and consumed by at most 1 node (`out_degree <= 1` per wire).
    Edge weights in `self.dag` carry the SSA wire label `str(QubitSSA(qubit, version))`.
    """

    def __init__(
        self,
        module_name: str = "main",
        num_qubits: int = 0,
        num_clbits: int = 0,
        global_phase: float = 0.0,
        metadata: dict[str, Any] | None = None,
        *,
        name: str | None = None,
    ) -> None:
        self.module_name = name if name is not None else module_name
        self.num_qubits = num_qubits
        self.num_clbits = num_clbits
        self.global_phase = float(global_phase)
        self.metadata: dict[str, Any] = dict(metadata) if metadata else {}

        self.dag: rx.PyDAG = rx.PyDAG(check_cycle=True)
        self._qubit_versions: dict[int, int] = {}
        self._wire_producer: dict[str, int] = {}
        self._wire_consumer: dict[str, int] = {}

        for q in range(num_qubits):
            self._allocate_initial_wire(q)

    @property
    def name(self) -> str:
        return self.module_name

    @name.setter
    def name(self, value: str) -> None:
        self.module_name = value

    @property
    def ops(self) -> list[BohrOp]:
        return self.topological_ops(include_alloc=False)

    @property
    def qubits(self) -> list[QubitId]:
        return [QubitId(q) for q in range(self.num_qubits)]

    def _allocate_initial_wire(self, q: int) -> str:
        ssa = str(QubitSSA(q, 0))
        alloc_op = BohrOp(op="alloc", qubits=[q], in_ssa=[], out_ssa=[ssa])
        node_idx = self.dag.add_node(alloc_op)
        self._qubit_versions[q] = 0
        self._wire_producer[ssa] = node_idx
        return ssa

    def ensure_qubit(self, q: int) -> None:
        while self.num_qubits <= q:
            idx = self.num_qubits
            self.num_qubits += 1
            self._allocate_initial_wire(idx)

    def ensure_clbit(self, c: int) -> None:
        if c >= self.num_clbits:
            self.num_clbits = c + 1

    def current_ssa(self, q: int) -> str:
        self.ensure_qubit(q)
        return str(QubitSSA(q, self._qubit_versions[q]))

    def append_op(
        self,
        op: str | None = None,
        qubits: Sequence[int | QubitSSA] = (),
        params: Sequence[float] | None = None,
        clbits: Sequence[int] | None = None,
        metadata: dict[str, Any] | None = None,
        *,
        gate: str | None = None,
        condition_bit: int | None = None,
        condition_val: int = 1,
        unitary_matrix: np.ndarray | None = None,
    ) -> BohrOp:
        """Append a quantum operation in Linear SSA form, updating wire versions and DAG edges."""
        op_name = gate if op is None else op
        if op_name is None:
            raise ValueError("append_op requires 'op' or 'gate'")
        norm_qubits = [QubitId(q.index if hasattr(q, "index") else int(q)) for q in qubits]
        if len(set(norm_qubits)) != len(norm_qubits):
            raise LinearityError(f"Operation '{op_name}' has duplicate qubit arguments {norm_qubits} (violates linearity)")

        for q in norm_qubits:
            self.ensure_qubit(int(q))
        for c in clbits or ():
            self.ensure_clbit(int(c))

        in_ssa: list[str] = []
        out_ssa: list[str] = []
        for q in norm_qubits:
            qi = int(q)
            cur_v = self._qubit_versions[qi]
            cur_wire = str(QubitSSA(qi, cur_v))
            if cur_wire in self._wire_consumer:
                raise LinearityError(
                    f"SSA wire {cur_wire} is already consumed by node {self._wire_consumer[cur_wire]} (no-cloning)"
                )
            nxt_v = cur_v + 1
            nxt_wire = str(QubitSSA(qi, nxt_v))
            in_ssa.append(cur_wire)
            out_ssa.append(nxt_wire)
            self._qubit_versions[qi] = nxt_v

        meta = dict(metadata) if metadata else {}
        if condition_bit is not None:
            meta["condition"] = {"bit": int(condition_bit), "value": int(condition_val)}
        if unitary_matrix is not None:
            meta["matrix"] = unitary_matrix

        bohr_op = BohrOp(
            op=op_name.lower(),
            qubits=norm_qubits,
            params=[float(p) for p in (params or ())],
            in_ssa=in_ssa,
            out_ssa=out_ssa,
            clbits=[int(c) for c in (clbits or ())],
            metadata=meta,
        )
        node_idx = self.dag.add_node(bohr_op)

        for cur_wire, nxt_wire in zip(in_ssa, out_ssa, strict=False):
            prod_idx = self._wire_producer.get(cur_wire)
            if prod_idx is None:
                raise LinearityError(f"Input SSA wire {cur_wire} has no producer node")
            self._wire_consumer[cur_wire] = node_idx
            self.dag.add_edge(prod_idx, node_idx, cur_wire)
            self._wire_producer[nxt_wire] = node_idx

        return bohr_op

    def append_raw_ssa_op(self, bohr_op: BohrOp) -> int:
        """Append a pre-formed BohrOp with explicit `in_ssa` and `out_ssa`, enforcing SSA linearity."""
        op_copy = bohr_op.copy()
        for q in op_copy.qubits:
            if q >= self.num_qubits:
                self.num_qubits = q + 1
        for c in op_copy.clbits:
            if c >= self.num_clbits:
                self.num_clbits = c + 1

        if op_copy.op == "alloc":
            q = op_copy.qubits[0]
            out_wire = op_copy.out_ssa[0]
            if out_wire in self._wire_producer:
                raise LinearityError(f"Duplicate producer for SSA wire {out_wire}")
            node_idx = self.dag.add_node(op_copy)
            self._wire_producer[out_wire] = node_idx
            parsed = QubitSSA.parse(out_wire)
            self._qubit_versions[q] = max(self._qubit_versions.get(q, 0), parsed.version)
            return node_idx

        if len(set(op_copy.qubits)) != len(op_copy.qubits):
            raise LinearityError(f"Duplicate qubits in op {op_copy.op}: {op_copy.qubits}")
        if len(op_copy.in_ssa) != len(op_copy.qubits) or len(op_copy.out_ssa) != len(op_copy.qubits):
            raise LinearityError(
                f"Op {op_copy.op} must have matching lengths for qubits ({len(op_copy.qubits)}), "
                f"in_ssa ({len(op_copy.in_ssa)}), and out_ssa ({len(op_copy.out_ssa)})"
            )

        node_idx = self.dag.add_node(op_copy)
        for q, in_w, out_w in zip(op_copy.qubits, op_copy.in_ssa, op_copy.out_ssa, strict=False):
            if in_w not in self._wire_producer:
                raise LinearityError(f"Use of undefined SSA wire {in_w} in op {op_copy.op}")
            if in_w in self._wire_consumer:
                raise LinearityError(
                    f"SSA wire {in_w} consumed more than once (by node {self._wire_consumer[in_w]} and {node_idx})"
                )
            if out_w in self._wire_producer:
                raise LinearityError(f"SSA wire {out_w} defined more than once")
            prod_idx = self._wire_producer[in_w]
            self._wire_consumer[in_w] = node_idx
            self.dag.add_edge(prod_idx, node_idx, in_w)
            self._wire_producer[out_wire := out_w] = node_idx
            parsed_out = QubitSSA.parse(out_wire)
            self._qubit_versions[q] = max(self._qubit_versions.get(q, 0), parsed_out.version)
        return node_idx

    @classmethod
    def from_ops(
        cls,
        ops: list[BohrOp],
        module_name: str = "main",
        num_qubits: int = 0,
        num_clbits: int = 0,
        global_phase: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> BohrProgram:
        """Construct a fresh BohrProgram by re-numbering SSA versions sequentially from a list of operations."""
        max_q = num_qubits
        max_c = num_clbits
        for op in ops:
            if op.op == "alloc":
                for q in op.qubits:
                    max_q = max(max_q, q + 1)
                continue
            for q in op.qubits:
                max_q = max(max_q, q + 1)
            for c in op.clbits:
                max_c = max(max_c, c + 1)

        prog = cls(
            module_name=module_name,
            num_qubits=max_q,
            num_clbits=max_c,
            global_phase=global_phase,
            metadata=metadata,
        )
        for op in ops:
            if op.op == "alloc":
                continue
            prog.append_op(
                op=op.op,
                qubits=op.qubits,
                params=op.params,
                clbits=op.clbits,
                metadata=op.metadata,
            )
        prog.verify_linearity()
        return prog

    def verify_linearity(self) -> None:
        """
        Verify the Linear Quantum SSA invariants on `self.dag`:
        1. DAG is acyclic (`rx.is_directed_acyclic_graph`).
        2. Every SSA wire has at most 1 producer and at most 1 consumer.
        3. For every node with k qubit operands, in_degree == k (or 0 for alloc) and out_degree <= k.
        """
        if not rx.is_directed_acyclic_graph(self.dag):
            raise LinearityError("Bohr SSA graph contains a cycle")

        seen_producers: dict[str, int] = {}
        seen_consumers: dict[str, int] = {}

        for node_idx in self.dag.node_indices():
            node: BohrOp = self.dag[node_idx]
            if len(set(node.qubits)) != len(node.qubits):
                raise LinearityError(f"Node {node_idx} ({node.op}) has duplicate qubits {node.qubits}")

            in_edges = self.dag.in_edges(node_idx)
            out_edges = self.dag.out_edges(node_idx)

            if node.op == "alloc":
                if len(in_edges) != 0:
                    raise LinearityError(f"alloc node {node_idx} has non-zero in_degree {len(in_edges)}")
                if len(out_edges) > 1:
                    raise LinearityError(f"alloc node {node_idx} has out_degree {len(out_edges)} > 1")
            else:
                k = len(node.qubits)
                if len(in_edges) != k:
                    raise LinearityError(
                        f"Node {node_idx} ({node.op}) has in_degree {len(in_edges)} != qubit arity {k}"
                    )
                if len(out_edges) > k:
                    raise LinearityError(
                        f"Node {node_idx} ({node.op}) has out_degree {len(out_edges)} > qubit arity {k}"
                    )

            for w in node.out_ssa:
                if w in seen_producers:
                    raise LinearityError(f"SSA wire {w} produced by multiple nodes")
                seen_producers[w] = node_idx
            for w in node.in_ssa:
                if w in seen_consumers:
                    raise LinearityError(f"SSA wire {w} consumed by multiple nodes")
                seen_consumers[w] = node_idx

            # Check per-wire out_degree <= 1
            out_wire_counts: dict[str, int] = {}
            for _, _, wire_label in out_edges:
                out_wire_counts[wire_label] = out_wire_counts.get(wire_label, 0) + 1
                if out_wire_counts[wire_label] > 1:
                    raise LinearityError(f"SSA wire {wire_label} branches to multiple consumers")

    def topological_ops(self, include_alloc: bool = False) -> list[BohrOp]:
        """Return operations in deterministic topological order with terminal measurements at the end."""
        # Nodes are appended in causal order; verify topological ordering and defer terminal measurements
        node_list = list(self.dag.node_indices())
        cond_bits: set[int] = set()
        for idx in node_list:
            op_node: BohrOp = self.dag[idx]
            if op_node.condition_bit is not None:
                cond_bits.add(op_node.condition_bit)

        alloc_ops: list[BohrOp] = []
        body_ops: list[BohrOp] = []
        term_meas_ops: list[BohrOp] = []

        for idx in node_list:
            op: BohrOp = self.dag[idx]
            if op.op == "alloc":
                if include_alloc:
                    alloc_ops.append(op)
                continue
            is_terminal_measure = (
                op.op == "measure"
                and self.dag.out_degree(idx) == 0
                and not any(c in cond_bits for c in op.clbits)
            )
            if is_terminal_measure:
                term_meas_ops.append(op)
            else:
                body_ops.append(op)

        return alloc_ops + body_ops + term_meas_ops

    def copy(self) -> BohrProgram:
        return BohrProgram.from_ops(
            ops=self.topological_ops(include_alloc=False),
            module_name=self.module_name,
            num_qubits=self.num_qubits,
            num_clbits=self.num_clbits,
            global_phase=self.global_phase,
            metadata=copy.deepcopy(self.metadata),
        )

    def gate_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for op in self.topological_ops(include_alloc=False):
            counts[op.op] = counts.get(op.op, 0) + 1
        return counts

    def two_qubit_gate_count(self) -> int:
        return sum(
            1
            for op in self.topological_ops(include_alloc=False)
            if len(op.qubits) == 2 and op.op not in NON_UNITARY_OPS
        )

    def depth(self) -> int:
        """Compute circuit depth across unitary and measurement operations."""
        qubit_layer: dict[int, int] = {q: 0 for q in range(self.num_qubits)}
        for op in self.topological_ops(include_alloc=False):
            if op.op == "barrier":
                continue
            cur = max((qubit_layer.get(q, 0) for q in op.qubits), default=0)
            nxt = cur + 1
            for q in op.qubits:
                qubit_layer[q] = nxt
        return max(qubit_layer.values(), default=0)

    verify_ssa = verify_linearity

    def to_bhr_text(self) -> str:
        from bohr.codec import dump_bhr

        return dump_bhr(self)

    def to_json(self, indent: int = 2) -> str:
        from bohr.codec import dump_bhr_json

        return dump_bhr_json(self, indent=indent)

    @classmethod
    def from_json(cls, source: str | dict[str, Any]) -> BohrProgram:
        from bohr.codec import load_bhr_json

        return load_bhr_json(source)


BohrDAG = BohrProgram



def apply_single_qubit_matrix(state_or_unitary: np.ndarray, mat: np.ndarray, q: int, num_qubits: int) -> np.ndarray:
    """Apply a 2x2 matrix to qubit `q` (big-endian: q=0 is MSB) of a 2^N x 2^N unitary or 2^N statevector."""
    is_unitary = state_or_unitary.ndim == 2
    shape = [2] * num_qubits + ([2**num_qubits] if is_unitary else [])
    tensor = state_or_unitary.reshape(shape)
    tensor = np.tensordot(mat, tensor, axes=([1], [q]))
    tensor = np.moveaxis(tensor, 0, q)
    return tensor.reshape(state_or_unitary.shape)


def apply_two_qubit_matrix(
    state_or_unitary: np.ndarray, mat: np.ndarray, q0: int, q1: int, num_qubits: int
) -> np.ndarray:
    """Apply a 4x4 matrix to qubits `(q0, q1)` (big-endian) of a 2^N x 2^N unitary or 2^N statevector."""
    is_unitary = state_or_unitary.ndim == 2
    shape = [2] * num_qubits + ([2**num_qubits] if is_unitary else [])
    tensor = state_or_unitary.reshape(shape)
    mat4 = mat.reshape(2, 2, 2, 2)
    tensor = np.tensordot(mat4, tensor, axes=([2, 3], [q0, q1]))
    # axes 0, 1 of tensor are now the new q0, q1; move them back to positions q0, q1
    if q0 < q1:
        tensor = np.moveaxis(tensor, [0, 1], [q0, q1])
    else:
        tensor = np.moveaxis(tensor, [0, 1], [q0, q1])
    return tensor.reshape(state_or_unitary.shape)


def simulate_unitary(prog: BohrProgram, max_qubits: int = 10) -> np.ndarray:
    """
    Compute the exact 2^N x 2^N unitary matrix of the unitary subcircuit of `prog`.
    Big-endian convention: qubit 0 is the most significant bit.
    """
    n = prog.num_qubits
    if n > max_qubits:
        raise ValueError(f"Unitary simulation requested for N={n} > max_qubits={max_qubits}")
    dim = 1 << n
    u = np.eye(dim, dtype=np.complex128) * np.exp(1.0j * prog.global_phase)

    for op in prog.topological_ops(include_alloc=False):
        if op.op == "measure" and "absorbed_pre_measure_unitary" in op.metadata:
            m1 = _decode_complex_matrix(op.metadata["absorbed_pre_measure_unitary"])
            u = apply_single_qubit_matrix(u, m1, op.qubits[0], n)
            continue
        if op.op in NON_UNITARY_OPS:
            continue
        if len(op.qubits) == 1:
            m1 = gate_matrix_1q(op.op, op.params, op.metadata)
            u = apply_single_qubit_matrix(u, m1, op.qubits[0], n)
        elif len(op.qubits) == 2:
            m2 = gate_matrix_2q(op.op, op.params, op.metadata)
            u = apply_two_qubit_matrix(u, m2, int(op.qubits[0]), int(op.qubits[1]), n)
        else:
            raise ValueError(f"Unsupported arity {len(op.qubits)} for op '{op.op}' in simulate_unitary")
    return np.asarray(u, dtype=np.complex128)

