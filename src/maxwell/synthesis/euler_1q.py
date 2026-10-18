"""1-Qubit Euler Synthesis across all 7 hardware bases."""

from __future__ import annotations

import math

import numpy as np

from bohr.passes.su2_fusion import (
    extract_zyz_angles,
    is_identity_1q,
    normalize_angle,
)
from maxwell.ir import MaxwellInst

_EPS = 1e-8


def synthesize_1q_unitary(
    u: np.ndarray,
    qubit: int,
    basis: str,
    condition_bit: int | None = None,
    condition_val: int = 1,
) -> list[MaxwellInst]:
    """Synthesize a 2x2 unitary matrix `u` onto physical `qubit` in target `basis`.

    Supported bases:
    - `zsx`: `rz(θ)`, `sx`, `x` (IBM, OQC, Alice & Bob, Photonic)
    - `rx_pi2_rz`: `rz(θ)`, `rx(±pi/2)`, `rx(pi)` (Rigetti, Silicon Spin)
    - `u1q_rz`: `u1q(θ, φ)`, `rz(λ)` (Quantinuum)
    - `prx`: `prx(θ, φ)` / `r(θ, φ)` + `rz(λ)` (IQM, Neutral Atom, AQT)
    - `phased_xz`: `phased_xz(x_rad, z_rad, axis_phi)` (Google Sycamore / Willow)
    - `gpi`: `gpi(φ)`, `gpi2(φ)` + virtual `rz(λ)` (IonQ)
    - `discrete`: Clifford+T `{h, s, sdg, t, tdg, x, y, z}` (Topological Majorana)
    """
    if is_identity_1q(u):
        return []

    theta, phi, lam = extract_zyz_angles(u)

    def inst(gate: str, params: tuple[float, ...] = ()) -> MaxwellInst:
        clean_params = tuple(float(p) for p in params)
        return MaxwellInst(
            gate=gate,
            qubits=(qubit,),
            params=clean_params,
            condition_bit=condition_bit,
            condition_val=condition_val,
        )

    def emit_rz(angle: float) -> list[MaxwellInst]:
        a = normalize_angle(angle)
        if abs(a) < _EPS:
            return []
        return [inst("rz", (a,))]

    if basis in ("zsx", "rx_pi2_rz"):
        pulse_gate = "sx" if basis == "zsx" else "rx"
        pulse_params: tuple[float, ...] = () if basis == "zsx" else (math.pi / 2.0,)

        if abs(theta) < _EPS:
            return emit_rz(phi + lam)

        if abs(theta - math.pi) < _EPS:
            out: list[MaxwellInst] = []
            if basis == "zsx":
                out.append(inst("x"))
            else:
                out.append(inst("rx", (math.pi,)))
            out.extend(emit_rz(phi - lam + math.pi))
            return out

        if abs(theta - math.pi / 2.0) < _EPS:
            # U3(pi/2, phi, lam) = Rz(phi + pi/2) * SX * Rz(lam - pi/2)
            out = []
            out.extend(emit_rz(lam - math.pi / 2.0))
            out.append(inst(pulse_gate, pulse_params))
            out.extend(emit_rz(phi + math.pi / 2.0))
            return out

        # General theta: U3(theta, phi, lam) = Rz(phi + pi) * SX * Rz(theta + pi) * SX * Rz(lam)
        out = []
        out.extend(emit_rz(lam))
        out.append(inst(pulse_gate, pulse_params))
        out.extend(emit_rz(theta + math.pi))
        out.append(inst(pulse_gate, pulse_params))
        out.extend(emit_rz(phi + math.pi))
        return out

    if basis == "u1q_rz":
        # U3(theta, phi, lam) = Rz(phi + lam) * u1q(theta, pi/2 - lam)
        out = []
        if abs(theta) >= _EPS:
            out.append(inst("u1q", (normalize_angle(theta), normalize_angle(math.pi / 2.0 - lam))))
        out.extend(emit_rz(phi + lam))
        return out

    if basis == "prx":
        # U3(theta, phi, lam) = Rz(phi + lam) * prx(theta, pi/2 - lam)
        out = []
        if abs(theta) >= _EPS:
            out.append(inst("prx", (normalize_angle(theta), normalize_angle(math.pi / 2.0 - lam))))
        out.extend(emit_rz(phi + lam))
        return out

    if basis == "phased_xz":
        # PhasedXZ(x_rad, z_rad, axis_phi) = Rz(z_rad) * prx(x_rad, axis_phi)
        return [
            inst(
                "phased_xz",
                (
                    normalize_angle(theta),
                    normalize_angle(phi + lam),
                    normalize_angle(math.pi / 2.0 - lam),
                ),
            )
        ]

    if basis == "gpi":
        # U3(theta, phi, lam) = Rz(phi + theta + lam) * GPI2(pi - theta - lam) * GPI2(-lam)
        if abs(theta) < _EPS:
            return emit_rz(phi + lam)
        if abs(theta - math.pi) < _EPS:
            # U3(pi, phi, lam) = Rz(phi) * Ry(pi) * Rz(lam) = i * Rz(phi) * GPI(pi/2) * Rz(lam)
            # = i * Rz(phi + lam) * GPI(pi/2 - lam)
            out = [inst("gpi", (normalize_angle(math.pi / 2.0 - lam),))]
            out.extend(emit_rz(phi + lam))
            return out
        if abs(theta - math.pi / 2.0) < _EPS:
            # U3(pi/2, phi, lam) = Rz(phi + lam) * GPI2(pi/2 - lam)
            out = [inst("gpi2", (normalize_angle(math.pi / 2.0 - lam),))]
            out.extend(emit_rz(phi + lam))
            return out

        out = [
            inst("gpi2", (normalize_angle(-lam),)),
            inst("gpi2", (normalize_angle(math.pi - theta - lam),)),
        ]
        out.extend(emit_rz(phi + theta + lam))
        return out

    if basis == "discrete":
        return _synthesize_discrete_clifford_t(theta, phi, lam, qubit, condition_bit, condition_val)

    raise ValueError(f"Unsupported 1Q synthesis basis: '{basis}'")


def _synthesize_discrete_clifford_t(
    theta: float,
    phi: float,
    lam: float,
    qubit: int,
    condition_bit: int | None,
    condition_val: int,
) -> list[MaxwellInst]:
    """Synthesize 1Q unitary into discrete Clifford+T basis `{h, s, sdg, t, tdg, x, z}`."""
    def inst(gate: str) -> MaxwellInst:
        return MaxwellInst(
            gate=gate,
            qubits=(qubit,),
            condition_bit=condition_bit,
            condition_val=condition_val,
        )

    def rz_discrete(angle: float) -> list[MaxwellInst]:
        a = normalize_angle(angle)
        if abs(a) < _EPS:
            return []
        # Map multiples of pi/4 to exact S, Sdg, Z, T, Tdg sequences
        k = int(round(a / (math.pi / 4.0))) % 8
        mapping: dict[int, list[str]] = {
            0: [],
            1: ["t"],
            2: ["s"],
            3: ["s", "t"],
            4: ["z"],
            5: ["z", "t"],
            6: ["sdg"],
            7: ["tdg"],
        }
        return [inst(g) for g in mapping.get(k, ["t"])]

    if abs(theta) < _EPS:
        return rz_discrete(phi + lam)

    if abs(theta - math.pi) < _EPS:
        out = [inst("x")]
        out.extend(rz_discrete(phi - lam + math.pi))
        return out

    if abs(theta - math.pi / 2.0) < _EPS:
        # Ry(pi/2) = H * Z = Z * H? Wait: H * Z = [[1, -1], [1, 1]] / sqrt(2) = Ry(pi/2)!
        # So U3(pi/2, phi, lam) = Rz(phi) * H * Z * Rz(lam) = Rz(phi) * H * Rz(lam + pi)
        out = rz_discrete(lam + math.pi)
        out.append(inst("h"))
        out.extend(rz_discrete(phi))
        return out

    # General angle via H * Rz(theta) * H = Rx(theta) and Ry(theta) = S * H * Rz(theta) * H * Sdg
    out = rz_discrete(lam)
    out.append(inst("sdg"))
    out.append(inst("h"))
    out.extend(rz_discrete(theta))
    out.append(inst("h"))
    out.append(inst("s"))
    out.extend(rz_discrete(phi))
    return out
