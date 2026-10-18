"""LLVM Quantum Intermediate Representation (QIR) Base and Adaptive Profile Emitters."""

from __future__ import annotations

from maxwell.ir import MaxwellInst, MaxwellProgram
from maxwell.registry.loader import ChipRecord


def _qir_ptr(kind: str, idx: int) -> str:
    if idx == 0:
        return f"%{kind}* null"
    return f"%{kind}* inttoptr (i64 {idx} to %{kind}*)"


def _emit_qir_inst_calls(inst: MaxwellInst) -> list[str]:
    g = inst.gate.lower()
    calls: list[str] = []
    if g in ("barrier", "nop"):
        return calls

    if g == "measure":
        q = inst.qubits[0]
        b = inst.clbits[0] if inst.clbits else 0
        calls.append(
            f"  call void @__quantum__qis__mz__body({_qir_ptr('Qubit', q)}, {_qir_ptr('Result', b)})"
        )
        return calls

    if g == "reset":
        q = inst.qubits[0]
        calls.append(f"  call void @__quantum__qis__reset__body({_qir_ptr('Qubit', q)})")
        return calls

    if len(inst.qubits) == 1:
        q = inst.qubits[0]
        q_ptr = _qir_ptr("Qubit", q)
        if g in ("u1q", "prx", "r"):
            theta, phi = inst.params[0], inst.params[1]
            calls.append(
                f"  call void @__quantum__qis__u1q__body(double {theta:.10e}, double {phi:.10e}, {q_ptr})"
            )
        elif g in ("rx", "ry", "rz"):
            theta = inst.params[0] if inst.params else 0.0
            calls.append(
                f"  call void @__quantum__qis__{g}__body(double {theta:.10e}, {q_ptr})"
            )
        elif g in ("gpi", "gpi2"):
            phi = inst.params[0] if inst.params else 0.0
            calls.append(
                f"  call void @__quantum__qis__{g}__body(double {phi:.10e}, {q_ptr})"
            )
        else:
            calls.append(f"  call void @__quantum__qis__{g}__body({q_ptr})")
    elif len(inst.qubits) == 2:
        q0, q1 = inst.qubits[0], inst.qubits[1]
        p0, p1 = _qir_ptr("Qubit", q0), _qir_ptr("Qubit", q1)
        if g in ("rzz", "rxx"):
            theta = inst.params[0] if inst.params else 0.0
            calls.append(
                f"  call void @__quantum__qis__{g}__body(double {theta:.10e}, {p0}, {p1})"
            )
        elif g == "zz" and inst.params:
            theta = inst.params[0]
            calls.append(
                f"  call void @__quantum__qis__rzz__body(double {theta:.10e}, {p0}, {p1})"
            )
        else:
            calls.append(f"  call void @__quantum__qis__{g}__body({p0}, {p1})")
    return calls


def emit_qir_base(program: MaxwellProgram, chip: ChipRecord | None = None) -> str:
    """Emit LLVM QIR Base Profile IR."""
    max_q = max([program.num_qubits] + [q + 1 for inst in program.instructions for q in inst.qubits])
    max_r = max(1, program.num_clbits)
    entry_name = program.name or "main"

    lines = [
        f"; ModuleID = '{entry_name}'",
        "%Qubit = type opaque",
        "%Result = type opaque",
        "",
        f"define void @{entry_name}() #0 {{",
        "entry:",
    ]

    for inst in program.instructions:
        lines.extend(_emit_qir_inst_calls(inst))

    lines.append(
        f"  call void @__quantum__rt__array_record_output(i64 {max_r}, i8* null)"
    )
    for b in range(max_r):
        lines.append(
            f"  call void @__quantum__rt__result_record_output({_qir_ptr('Result', b)}, i8* null)"
        )
    lines.extend(
        [
            "  ret void",
            "}",
            "",
            "declare void @__quantum__qis__mz__body(%Qubit*, %Result*)",
            "declare void @__quantum__qis__reset__body(%Qubit*)",
            "declare void @__quantum__qis__u1q__body(double, double, %Qubit*)",
            "declare void @__quantum__qis__rz__body(double, %Qubit*)",
            "declare void @__quantum__qis__rx__body(double, %Qubit*)",
            "declare void @__quantum__qis__zz__body(%Qubit*, %Qubit*)",
            "declare void @__quantum__qis__rzz__body(double, %Qubit*, %Qubit*)",
            "declare void @__quantum__qis__cz__body(%Qubit*, %Qubit*)",
            "declare void @__quantum__qis__cx__body(%Qubit*, %Qubit*)",
            "declare void @__quantum__rt__array_record_output(i64, i8*)",
            "declare void @__quantum__rt__result_record_output(%Result*, i8*)",
            "",
            f'attributes #0 = {{ "EntryPoint" "requiredQubits"="{max_q}" "requiredResults"="{max_r}" }}',
        ]
    )
    return "\n".join(lines) + "\n"


def emit_qir_adaptive(program: MaxwellProgram, chip: ChipRecord | None = None) -> str:
    """Emit LLVM QIR Adaptive Profile IR with `br i1` basic-block branching."""
    max_q = max([program.num_qubits] + [q + 1 for inst in program.instructions for q in inst.qubits])
    max_r = max(1, program.num_clbits)
    entry_name = program.name or "main"

    lines = [
        f"; ModuleID = '{entry_name}'",
        "%Qubit = type opaque",
        "%Result = type opaque",
        "",
        f"define void @{entry_name}() #0 {{",
        "entry:",
    ]

    branch_id = 0
    for inst in program.instructions:
        if inst.condition_bit is not None:
            branch_id += 1
            b = inst.condition_bit
            lines.append(
                f"  %cond_{branch_id} = call i1 @__quantum__qis__read_result__body({_qir_ptr('Result', b)})"
            )
            then_lbl = f"then_{branch_id}"
            cont_lbl = f"continue_{branch_id}"
            if inst.condition_val == 1:
                lines.append(f"  br i1 %cond_{branch_id}, label %{then_lbl}, label %{cont_lbl}")
            else:
                lines.append(f"  br i1 %cond_{branch_id}, label %{cont_lbl}, label %{then_lbl}")
            lines.append(f"{then_lbl}:")
            lines.extend(_emit_qir_inst_calls(inst))
            lines.append(f"  br label %{cont_lbl}")
            lines.append(f"{cont_lbl}:")
        else:
            lines.extend(_emit_qir_inst_calls(inst))

    lines.append(
        f"  call void @__quantum__rt__array_record_output(i64 {max_r}, i8* null)"
    )
    for b in range(max_r):
        lines.append(
            f"  call void @__quantum__rt__result_record_output({_qir_ptr('Result', b)}, i8* null)"
        )
    lines.extend(
        [
            "  ret void",
            "}",
            "",
            "declare void @__quantum__qis__mz__body(%Qubit*, %Result*)",
            "declare i1 @__quantum__qis__read_result__body(%Result*)",
            "declare void @__quantum__qis__reset__body(%Qubit*)",
            "declare void @__quantum__qis__u1q__body(double, double, %Qubit*)",
            "declare void @__quantum__qis__rz__body(double, %Qubit*)",
            "declare void @__quantum__qis__rx__body(double, %Qubit*)",
            "declare void @__quantum__qis__zz__body(%Qubit*, %Qubit*)",
            "declare void @__quantum__qis__rzz__body(double, %Qubit*, %Qubit*)",
            "declare void @__quantum__qis__cz__body(%Qubit*, %Qubit*)",
            "declare void @__quantum__qis__cx__body(%Qubit*, %Qubit*)",
            "declare void @__quantum__rt__array_record_output(i64, i8*)",
            "declare void @__quantum__rt__result_record_output(%Result*, i8*)",
            "",
            f'attributes #0 = {{ "EntryPoint" "qir_profiles"="adaptive_profile" "requiredQubits"="{max_q}" "requiredResults"="{max_r}" }}',
        ]
    )
    return "\n".join(lines) + "\n"
