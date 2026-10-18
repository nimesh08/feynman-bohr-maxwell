"""Abstract Syntax Tree (AST) and source-span diagnostics for Feynman (.fyn)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class SourceSpan:
    """1-indexed line and column span in a `.fyn` source file."""

    line: int = 1
    col: int = 1
    end_line: int = 1
    end_col: int = 1

    def __str__(self) -> str:
        return f"{self.line}:{self.col}"


@dataclass(frozen=True)
class FeynmanDiagnostic:
    """Structured compiler diagnostic with rule code (`F1`-`F6` or `SYNTAX`) and source span."""

    code: str
    message: str
    span: SourceSpan = field(default_factory=SourceSpan)

    def __str__(self) -> str:
        return f"[{self.code}] line {self.span.line}, col {self.span.col}: {self.message}"


class FeynmanError(ValueError):
    """Raised when parsing or static verification (`F1`-`F6`) fails on a `.fyn` program."""

    def __init__(self, diagnostics: list[FeynmanDiagnostic] | FeynmanDiagnostic) -> None:
        if isinstance(diagnostics, FeynmanDiagnostic):
            self.diagnostics = [diagnostics]
        else:
            self.diagnostics = list(diagnostics)
        msg = "\n".join(str(d) for d in self.diagnostics)
        super().__init__(msg)

    @property
    def diagnostic(self) -> FeynmanDiagnostic:
        return self.diagnostics[0]

    def format_diagnostic(self, source: str = "", filename: str = "<input>.fyn") -> str:
        lines = source.splitlines()
        parts: list[str] = []
        for d in self.diagnostics:
            parts.append(f"{filename}:{d.span.line}:{d.span.col}: error[{d.code}]: {d.message}")
            if 1 <= d.span.line <= len(lines):
                src_line = lines[d.span.line - 1]
                parts.append(f"  {d.span.line} | {src_line}")
                caret_col = max(0, d.span.col - 1)
                parts.append(f"    | {' ' * caret_col}^")
        return "\n".join(parts)


@dataclass
class QArg:
    reg: str
    index_expr: str | None = None
    end_expr: str | None = None
    span: SourceSpan = field(default_factory=SourceSpan)


@dataclass
class CArg:
    reg: str
    index_expr: str | None = None
    end_expr: str | None = None
    span: SourceSpan = field(default_factory=SourceSpan)


@dataclass
class Modifier:
    kind: str  # "inverse" | "ctrl" | "pow"
    arg_expr: str | None = None
    span: SourceSpan = field(default_factory=SourceSpan)


@dataclass
class QRegDecl:
    name: str
    size: int
    span: SourceSpan = field(default_factory=SourceSpan)


@dataclass
class CRegDecl:
    name: str
    size: int
    span: SourceSpan = field(default_factory=SourceSpan)


@dataclass
class KetDecl:
    name: str
    declared_dim: int | None
    amplitudes_expr: list[str]
    span: SourceSpan = field(default_factory=SourceSpan)


@dataclass
class OperatorDecl:
    name: str
    declared_dim: int | None
    rows_expr: list[list[str]]
    span: SourceSpan = field(default_factory=SourceSpan)


@dataclass
class GateDecl:
    name: str
    params: list[str]
    qubits: list[str]
    body: list[Stmt]
    span: SourceSpan = field(default_factory=SourceSpan)


@dataclass
class GateCall:
    name: str
    params_expr: list[str]
    qargs: list[QArg]
    modifiers: list[Modifier] = field(default_factory=list)
    span: SourceSpan = field(default_factory=SourceSpan)


@dataclass
class ModifiedStmt:
    modifiers: list[Modifier]
    body: list[Stmt]
    span: SourceSpan = field(default_factory=SourceSpan)


@dataclass
class ComputeStmt:
    compute_body: list[Stmt]
    action_body: list[Stmt]
    span: SourceSpan = field(default_factory=SourceSpan)


@dataclass
class ForStmt:
    var: str
    start_expr: str
    end_expr: str
    inclusive: bool
    body: list[Stmt]
    span: SourceSpan = field(default_factory=SourceSpan)


@dataclass
class IfStmt:
    carg: CArg
    val_expr: str
    body: list[Stmt]
    span: SourceSpan = field(default_factory=SourceSpan)


@dataclass
class IsingStmt:
    kwargs_expr: dict[str, Any]
    qargs: list[QArg] = field(default_factory=list)
    body: list[Stmt] = field(default_factory=list)
    span: SourceSpan = field(default_factory=SourceSpan)


@dataclass
class RydbergStmt:
    kwargs_expr: dict[str, Any]
    qargs: list[QArg] = field(default_factory=list)
    span: SourceSpan = field(default_factory=SourceSpan)


@dataclass
class MeasureStmt:
    qargs: list[QArg]
    cargs: list[CArg]
    span: SourceSpan = field(default_factory=SourceSpan)


@dataclass
class ResetStmt:
    qargs: list[QArg]
    span: SourceSpan = field(default_factory=SourceSpan)


@dataclass
class BarrierStmt:
    qargs: list[QArg]
    span: SourceSpan = field(default_factory=SourceSpan)


@dataclass
class PrepareStmt:
    qargs: list[QArg]
    ket_name: str
    span: SourceSpan = field(default_factory=SourceSpan)


Stmt = (
    QRegDecl
    | CRegDecl
    | KetDecl
    | OperatorDecl
    | GateDecl
    | GateCall
    | ModifiedStmt
    | ComputeStmt
    | ForStmt
    | IfStmt
    | IsingStmt
    | RydbergStmt
    | MeasureStmt
    | ResetStmt
    | BarrierStmt
    | PrepareStmt
)


@dataclass
class FeynmanProgram:
    module_name: str
    statements: list[Stmt] = field(default_factory=list)
    span: SourceSpan = field(default_factory=SourceSpan)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
