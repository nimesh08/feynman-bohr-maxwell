"""Parser and complex expression evaluator for the Feynman (.fyn) language."""

from __future__ import annotations

import ast
import cmath
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from feynman.ast import (
    BarrierStmt,
    CArg,
    ComputeStmt,
    CRegDecl,
    FeynmanDiagnostic,
    FeynmanError,
    FeynmanProgram,
    ForStmt,
    GateCall,
    GateDecl,
    IfStmt,
    IsingStmt,
    KetDecl,
    MeasureStmt,
    ModifiedStmt,
    Modifier,
    OperatorDecl,
    PrepareStmt,
    QArg,
    QRegDecl,
    ResetStmt,
    RydbergStmt,
    SourceSpan,
    Stmt,
)

GRAMMAR_PATH = Path(__file__).with_name("grammar.lark")


def load_grammar_text() -> str:
    """Return the EBNF grammar specification from `grammar.lark`."""
    return GRAMMAR_PATH.read_text(encoding="utf-8")


def eval_complex_expr(expr: str, env: dict[str, complex | float | int] | None = None) -> complex:
    """Evaluate a scalar arithmetic expression (supporting `pi`, `i`/`j`, `sqrt`, `exp`, `sin`, `cos`)."""
    s = expr.strip()
    # Replace standalone `i` or numeric `<num>i` with Python `1j` / `<num>j`
    s_norm = re.sub(r"(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)i\b", r"\1j", s)
    s_norm = s_norm.replace("^", "**")

    local_env: dict[str, Any] = {
        "pi": math.pi,
        "π": math.pi,
        "tau": 2.0 * math.pi,
        "e": math.e,
        "i": 1.0j,
        "j": 1.0j,
        "I": 1.0j,
    }
    if env:
        local_env.update(env)

    try:
        tree = ast.parse(s_norm, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid mathematical expression '{expr}': {exc}") from exc

    def _eval(node: ast.AST) -> complex:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, complex)):
            return complex(node.value)
        if isinstance(node, ast.Name):
            if node.id in local_env:
                return complex(local_env[node.id])
            raise ValueError(f"Undefined symbol '{node.id}' in expression '{expr}'")
        if isinstance(node, ast.UnaryOp):
            v = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.USub):
                return -v
        if isinstance(node, ast.BinOp):
            lval = _eval(node.left)
            rval = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return lval + rval
            if isinstance(node.op, ast.Sub):
                return lval - rval
            if isinstance(node.op, ast.Mult):
                return lval * rval
            if isinstance(node.op, ast.Div):
                return lval / rval
            if isinstance(node.op, ast.FloorDiv):
                return complex(int(lval.real) // int(rval.real))
            if isinstance(node.op, ast.Mod):
                return complex(lval.real % rval.real)
            if isinstance(node.op, ast.Pow):
                return lval**rval
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id
            args = [_eval(a) for a in node.args]
            if fname == "sqrt" and len(args) == 1:
                return cmath.sqrt(args[0]) if args[0].imag != 0 or args[0].real < 0 else complex(math.sqrt(args[0].real))
            if fname == "exp" and len(args) == 1:
                return cmath.exp(args[0])
            if fname == "sin" and len(args) == 1:
                return cmath.sin(args[0])
            if fname == "cos" and len(args) == 1:
                return cmath.cos(args[0])
            if fname == "tan" and len(args) == 1:
                return cmath.tan(args[0])
            if fname == "acos" and len(args) == 1:
                return complex(math.acos(args[0].real))
            if fname == "asin" and len(args) == 1:
                return complex(math.asin(args[0].real))
            if fname == "atan" and len(args) == 1:
                return complex(math.atan(args[0].real))
        raise ValueError(f"Unsupported expression construct in '{expr}'")

    return _eval(tree)


def eval_real_expr(expr: str, env: dict[str, complex | float | int] | None = None) -> float:
    val = eval_complex_expr(expr, env)
    if abs(val.imag) > 1e-12:
        raise ValueError(f"Expected real scalar expression but got complex value {val} for '{expr}'")
    return float(val.real)


def eval_int_expr(expr: str, env: dict[str, complex | float | int] | None = None) -> int:
    val = eval_real_expr(expr, env)
    r = round(val)
    if abs(val - r) > 1e-9:
        raise ValueError(f"Expected integer expression but got {val} for '{expr}'")
    return int(r)


@dataclass
class _Token:
    kind: str
    value: str
    line: int
    col: int


_TOKEN_SPEC = [
    ("COMMENT", r"//[^\n]*|/\*[\s\S]*?\*/"),
    ("WS", r"\s+"),
    ("ARROW", r"->"),
    ("DOTDOT_EQ", r"\.\.="),
    ("DOTDOT", r"\.\."),
    ("LBRACE", r"\{"),
    ("RBRACE", r"\}"),
    ("LBRACK", r"\["),
    ("RBRACK", r"\]"),
    ("LPAREN", r"\("),
    ("RPAREN", r"\)"),
    ("SEMI", r";"),
    ("COMMA", r","),
    ("EQEQ", r"=="),
    ("EQ", r"="),
    ("AT", r"@"),
    ("IMAG", r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?i\b"),
    ("NUMBER", r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"),
    ("IDENT", r"[A-Za-z_][A-Za-z0-9_]*"),
    ("OP", r"[+\-*/^]"),
]

_MASTER_RE = re.compile("|".join(f"(?P<{name}>{pat})" for name, pat in _TOKEN_SPEC))


def _tokenize(source: str) -> list[_Token]:
    tokens: list[_Token] = []
    line = 1
    line_start = 0
    pos = 0
    n = len(source)

    while pos < n:
        m = _MASTER_RE.match(source, pos)
        if not m:
            col = pos - line_start + 1
            bad_ch = source[pos]
            raise FeynmanError(
                FeynmanDiagnostic(
                    code="SYNTAX",
                    message=f"Unexpected character {bad_ch!r}",
                    span=SourceSpan(line, col, line, col + 1),
                )
            )
        kind = m.lastgroup or "UNKNOWN"
        val = m.group()
        col = pos - line_start + 1
        if kind not in ("WS", "COMMENT"):
            tokens.append(_Token(kind=kind, value=val, line=line, col=col))
        newlines = val.count("\n")
        if newlines > 0:
            line += newlines
            line_start = pos + val.rfind("\n") + 1
        pos = m.end()

    tokens.append(_Token(kind="EOF", value="", line=line, col=pos - line_start + 1))
    return tokens


class _Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self, offset: int = 0) -> _Token:
        idx = min(self.pos + offset, len(self.tokens) - 1)
        return self.tokens[idx]

    def consume(self, expected_kind: str | None = None, expected_val: str | None = None) -> _Token:
        tok = self.peek()
        if expected_kind is not None and tok.kind != expected_kind:
            raise FeynmanError(
                FeynmanDiagnostic(
                    code="SYNTAX",
                    message=f"Expected {expected_kind}, got {tok.kind} ({tok.value!r})",
                    span=SourceSpan(tok.line, tok.col, tok.line, tok.col + len(tok.value)),
                )
            )
        if expected_val is not None and tok.value != expected_val:
            raise FeynmanError(
                FeynmanDiagnostic(
                    code="SYNTAX",
                    message=f"Expected {expected_val!r}, got {tok.value!r}",
                    span=SourceSpan(tok.line, tok.col, tok.line, tok.col + len(tok.value)),
                )
            )
        self.pos += 1
        return tok

    def match(self, kind: str | None = None, val: str | None = None) -> _Token | None:
        tok = self.peek()
        if kind is not None and tok.kind != kind:
            return None
        if val is not None and tok.value != val:
            return None
        self.pos += 1
        return tok

    def _span_from(self, start_tok: _Token, end_tok: _Token | None = None) -> SourceSpan:
        et = end_tok or self.tokens[max(0, self.pos - 1)]
        return SourceSpan(start_tok.line, start_tok.col, et.line, et.col + len(et.value))

    def parse_program(self) -> FeynmanProgram:
        start_tok = self.peek()
        if start_tok.kind == "IDENT" and start_tok.value == "module":
            self.consume("IDENT", "module")
            name_tok = self.consume("IDENT")
            self.consume("LBRACE")
            stmts: list[Stmt] = []
            while self.peek().kind not in ("RBRACE", "EOF"):
                stmts.append(self.parse_stmt())
            end_tok = self.consume("RBRACE")
            return FeynmanProgram(
                module_name=name_tok.value,
                statements=stmts,
                span=self._span_from(start_tok, end_tok),
            )
        else:
            stmts = []
            while self.peek().kind != "EOF":
                stmts.append(self.parse_stmt())
            return FeynmanProgram(
                module_name="main",
                statements=stmts,
                span=self._span_from(start_tok),
            )

    def parse_stmt(self) -> Stmt:
        tok = self.peek()
        if tok.kind != "IDENT":
            raise FeynmanError(
                FeynmanDiagnostic(
                    code="SYNTAX",
                    message=f"Unexpected token {tok.value!r} at start of statement",
                    span=SourceSpan(tok.line, tok.col, tok.line, tok.col + len(tok.value)),
                )
            )

        kw = tok.value
        if kw in ("qreg", "qubit"):
            return self.parse_qreg_decl()
        if kw in ("creg", "bit"):
            return self.parse_creg_decl()
        if kw == "ket":
            return self.parse_ket_decl()
        if kw == "operator":
            return self.parse_operator_decl()
        if kw in ("gate", "def"):
            return self.parse_gate_decl()
        if kw == "compute":
            return self.parse_compute_stmt()
        if kw == "for":
            return self.parse_for_stmt()
        if kw == "if":
            return self.parse_if_stmt()
        if kw == "ising_minimize":
            return self.parse_ising_stmt()
        if kw == "rydberg_evolve":
            return self.parse_rydberg_stmt()
        if kw in ("inverse", "ctrl", "pow"):
            return self.parse_modified_stmt()
        if kw == "measure":
            return self.parse_measure_stmt()
        if kw == "reset":
            return self.parse_reset_stmt()
        if kw == "barrier":
            return self.parse_barrier_stmt()
        if kw in ("prepare", "init"):
            return self.parse_prepare_stmt()
        if kw == "apply":
            self.consume("IDENT", "apply")
            return self.parse_gate_call()
        return self.parse_gate_call()

    def parse_qreg_decl(self) -> QRegDecl:
        start_tok = self.consume("IDENT")
        if start_tok.value == "qreg":
            name_tok = self.consume("IDENT")
            size = 1
            if self.match("LBRACK"):
                sz_str = self.read_expr_until({"RBRACK"})
                self.consume("RBRACK")
                size = eval_int_expr(sz_str)
            end_tok = self.consume("SEMI")
            return QRegDecl(name=name_tok.value, size=size, span=self._span_from(start_tok, end_tok))
        else:
            # qubit[N] q; or qubit q[N]; or qubit q;
            size = 1
            if self.match("LBRACK"):
                sz_str = self.read_expr_until({"RBRACK"})
                self.consume("RBRACK")
                size = eval_int_expr(sz_str)
            name_tok = self.consume("IDENT")
            if self.match("LBRACK"):
                sz_str = self.read_expr_until({"RBRACK"})
                self.consume("RBRACK")
                size = eval_int_expr(sz_str)
            end_tok = self.consume("SEMI")
            return QRegDecl(name=name_tok.value, size=size, span=self._span_from(start_tok, end_tok))

    def parse_creg_decl(self) -> CRegDecl:
        start_tok = self.consume("IDENT")
        if start_tok.value == "creg":
            name_tok = self.consume("IDENT")
            size = 1
            if self.match("LBRACK"):
                sz_str = self.read_expr_until({"RBRACK"})
                self.consume("RBRACK")
                size = eval_int_expr(sz_str)
            end_tok = self.consume("SEMI")
            return CRegDecl(name=name_tok.value, size=size, span=self._span_from(start_tok, end_tok))
        else:
            size = 1
            if self.match("LBRACK"):
                sz_str = self.read_expr_until({"RBRACK"})
                self.consume("RBRACK")
                size = eval_int_expr(sz_str)
            name_tok = self.consume("IDENT")
            if self.match("LBRACK"):
                sz_str = self.read_expr_until({"RBRACK"})
                self.consume("RBRACK")
                size = eval_int_expr(sz_str)
            end_tok = self.consume("SEMI")
            return CRegDecl(name=name_tok.value, size=size, span=self._span_from(start_tok, end_tok))

    def parse_ket_decl(self) -> KetDecl:
        start_tok = self.consume("IDENT", "ket")
        name_tok = self.consume("IDENT")
        declared_dim: int | None = None
        if self.match("LBRACK"):
            dim_str = self.read_expr_until({"RBRACK"})
            self.consume("RBRACK")
            declared_dim = eval_int_expr(dim_str)
        self.consume("EQ")
        self.consume("LBRACK")
        amps = self.read_expr_list(end_kind="RBRACK")
        self.consume("RBRACK")
        end_tok = self.consume("SEMI")
        return KetDecl(
            name=name_tok.value,
            declared_dim=declared_dim,
            amplitudes_expr=amps,
            span=self._span_from(start_tok, end_tok),
        )

    def parse_operator_decl(self) -> OperatorDecl:
        start_tok = self.consume("IDENT", "operator")
        name_tok = self.consume("IDENT")
        declared_dim: int | None = None
        if self.match("LBRACK"):
            dim_str = self.read_expr_until({"RBRACK"})
            self.consume("RBRACK")
            declared_dim = eval_int_expr(dim_str)
        self.consume("EQ")
        self.consume("LBRACK")
        rows: list[list[str]] = []
        while self.peek().kind != "RBRACK":
            self.consume("LBRACK")
            row = self.read_expr_list(end_kind="RBRACK")
            self.consume("RBRACK")
            rows.append(row)
            self.match("COMMA")
        self.consume("RBRACK")
        end_tok = self.consume("SEMI")
        return OperatorDecl(
            name=name_tok.value,
            declared_dim=declared_dim,
            rows_expr=rows,
            span=self._span_from(start_tok, end_tok),
        )

    def parse_gate_decl(self) -> GateDecl:
        start_tok = self.consume("IDENT")
        name_tok = self.consume("IDENT")
        params: list[str] = []
        if self.match("LPAREN"):
            while self.peek().kind != "RPAREN":
                params.append(self.consume("IDENT").value)
                self.match("COMMA")
            self.consume("RPAREN")
        qubits: list[str] = []
        while self.peek().kind != "LBRACE":
            qubits.append(self.consume("IDENT").value)
            self.match("COMMA")
        self.consume("LBRACE")
        body: list[Stmt] = []
        while self.peek().kind != "RBRACE":
            body.append(self.parse_stmt())
        end_tok = self.consume("RBRACE")
        return GateDecl(
            name=name_tok.value,
            params=params,
            qubits=qubits,
            body=body,
            span=self._span_from(start_tok, end_tok),
        )

    def parse_compute_stmt(self) -> ComputeStmt:
        start_tok = self.consume("IDENT", "compute")
        self.consume("LBRACE")
        comp_body: list[Stmt] = []
        while self.peek().kind != "RBRACE":
            comp_body.append(self.parse_stmt())
        self.consume("RBRACE")
        act_tok = self.consume("IDENT")
        if act_tok.value not in ("action", "apply"):
            raise FeynmanError(
                FeynmanDiagnostic(
                    code="SYNTAX",
                    message=f"Expected 'action' after compute block, got {act_tok.value!r}",
                    span=SourceSpan(act_tok.line, act_tok.col, act_tok.line, act_tok.col + len(act_tok.value)),
                )
            )
        self.consume("LBRACE")
        act_body: list[Stmt] = []
        while self.peek().kind != "RBRACE":
            act_body.append(self.parse_stmt())
        end_tok = self.consume("RBRACE")
        return ComputeStmt(
            compute_body=comp_body,
            action_body=act_body,
            span=self._span_from(start_tok, end_tok),
        )

    def parse_for_stmt(self) -> ForStmt:
        start_tok = self.consume("IDENT", "for")
        var_tok = self.consume("IDENT")
        self.consume("IDENT", "in")
        start_expr = self.read_expr_until({"DOTDOT", "DOTDOT_EQ"})
        inclusive = False
        if self.match("DOTDOT_EQ"):
            inclusive = True
        else:
            self.consume("DOTDOT")
        end_expr = self.read_expr_until({"LBRACE"})
        self.consume("LBRACE")
        body: list[Stmt] = []
        while self.peek().kind != "RBRACE":
            body.append(self.parse_stmt())
        end_tok = self.consume("RBRACE")
        return ForStmt(
            var=var_tok.value,
            start_expr=start_expr,
            end_expr=end_expr,
            inclusive=inclusive,
            body=body,
            span=self._span_from(start_tok, end_tok),
        )

    def parse_if_stmt(self) -> IfStmt:
        start_tok = self.consume("IDENT", "if")
        has_paren = self.match("LPAREN") is not None
        reg_tok = self.consume("IDENT")
        idx_expr: str | None = None
        end_c_tok = reg_tok
        if self.match("LBRACK"):
            idx_expr = self.read_expr_until({"RBRACK"})
            end_c_tok = self.consume("RBRACK")
        carg = CArg(reg=reg_tok.value, index_expr=idx_expr, span=self._span_from(reg_tok, end_c_tok))
        val_expr = "1"
        if self.match("EQEQ") or self.match("EQ"):
            stop_set = {"RPAREN"} if has_paren else {"LBRACE"}
            val_expr = self.read_expr_until(stop_set)
        if has_paren:
            self.consume("RPAREN")
        body: list[Stmt] = []
        if self.match("LBRACE"):
            while self.peek().kind != "RBRACE":
                body.append(self.parse_stmt())
            end_tok = self.consume("RBRACE")
        else:
            single_stmt = self.parse_stmt()
            body.append(single_stmt)
            end_tok = self.tokens[max(0, self.pos - 1)]
        return IfStmt(
            carg=carg,
            val_expr=val_expr,
            body=body,
            span=self._span_from(start_tok, end_tok),
        )

    def parse_kwargs_in_parens(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if not self.match("LPAREN"):
            return kwargs
        while self.peek().kind != "RPAREN":
            k_tok = self.consume("IDENT")
            self.consume("EQ")
            val_str = self.read_expr_until({"COMMA", "RPAREN"})
            kwargs[k_tok.value] = val_str
            self.match("COMMA")
        self.consume("RPAREN")
        return kwargs

    def parse_ising_stmt(self) -> IsingStmt:
        start_tok = self.consume("IDENT", "ising_minimize")
        kwargs = self.parse_kwargs_in_parens()
        if self.match("LBRACE"):
            body: list[Stmt] = []
            while self.peek().kind != "RBRACE":
                body.append(self.parse_stmt())
            end_tok = self.consume("RBRACE")
            return IsingStmt(kwargs_expr=kwargs, body=body, span=self._span_from(start_tok, end_tok))
        qargs = self.parse_qarg_list()
        end_tok = self.consume("SEMI")
        return IsingStmt(kwargs_expr=kwargs, qargs=qargs, span=self._span_from(start_tok, end_tok))

    def parse_rydberg_stmt(self) -> RydbergStmt:
        start_tok = self.consume("IDENT", "rydberg_evolve")
        kwargs = self.parse_kwargs_in_parens()
        qargs: list[QArg] = []
        if self.peek().kind != "SEMI":
            qargs = self.parse_qarg_list()
        end_tok = self.consume("SEMI")
        return RydbergStmt(kwargs_expr=kwargs, qargs=qargs, span=self._span_from(start_tok, end_tok))

    def parse_modified_stmt(self) -> GateCall | ModifiedStmt:
        start_tok = self.peek()
        modifiers: list[Modifier] = []
        while self.peek().kind == "IDENT" and self.peek().value in ("inverse", "ctrl", "pow"):
            m_tok = self.consume("IDENT")
            arg_str: str | None = None
            if self.match("LPAREN"):
                arg_str = self.read_expr_until({"RPAREN"})
                self.consume("RPAREN")
            elif m_tok.value == "ctrl":
                arg_str = "1"
            self.match("AT")
            modifiers.append(
                Modifier(
                    kind=m_tok.value,
                    arg_expr=arg_str,
                    span=SourceSpan(m_tok.line, m_tok.col, m_tok.line, m_tok.col + len(m_tok.value)),
                )
            )

        if self.match("LBRACE"):
            body: list[Stmt] = []
            while self.peek().kind != "RBRACE":
                body.append(self.parse_stmt())
            end_tok = self.consume("RBRACE")
            return ModifiedStmt(modifiers=modifiers, body=body, span=self._span_from(start_tok, end_tok))

        if self.peek().kind == "IDENT" and self.peek().value == "apply":
            self.consume("IDENT", "apply")
        gcall = self.parse_gate_call()
        gcall.modifiers = modifiers + gcall.modifiers
        gcall.span = self._span_from(start_tok)
        return gcall

    def parse_measure_stmt(self) -> MeasureStmt:
        start_tok = self.consume("IDENT", "measure")
        qargs = self.parse_qarg_list(stop_kinds={"ARROW", "SEMI"})
        cargs: list[CArg] = []
        if self.match("ARROW"):
            cargs = self.parse_carg_list()
        end_tok = self.consume("SEMI")
        return MeasureStmt(qargs=qargs, cargs=cargs, span=self._span_from(start_tok, end_tok))

    def parse_reset_stmt(self) -> ResetStmt:
        start_tok = self.consume("IDENT", "reset")
        qargs = self.parse_qarg_list()
        end_tok = self.consume("SEMI")
        return ResetStmt(qargs=qargs, span=self._span_from(start_tok, end_tok))

    def parse_barrier_stmt(self) -> BarrierStmt:
        start_tok = self.consume("IDENT", "barrier")
        qargs: list[QArg] = []
        if self.peek().kind != "SEMI":
            qargs = self.parse_qarg_list()
        end_tok = self.consume("SEMI")
        return BarrierStmt(qargs=qargs, span=self._span_from(start_tok, end_tok))

    def parse_prepare_stmt(self) -> PrepareStmt:
        start_tok = self.consume("IDENT")
        qargs = self.parse_qarg_list(stop_kinds={"EQ"})
        self.consume("EQ")
        ket_tok = self.consume("IDENT")
        end_tok = self.consume("SEMI")
        return PrepareStmt(qargs=qargs, ket_name=ket_tok.value, span=self._span_from(start_tok, end_tok))

    def parse_gate_call(self) -> GateCall:
        start_tok = self.consume("IDENT")
        params: list[str] = []
        if self.match("LPAREN"):
            params = self.read_expr_list(end_kind="RPAREN")
            self.consume("RPAREN")
        qargs = self.parse_qarg_list()
        end_tok = self.consume("SEMI")
        return GateCall(
            name=start_tok.value,
            params_expr=params,
            qargs=qargs,
            span=self._span_from(start_tok, end_tok),
        )

    def parse_qarg_list(self, stop_kinds: set[str] | None = None) -> list[QArg]:
        stops = stop_kinds or {"SEMI"}
        res: list[QArg] = []
        while self.peek().kind not in stops and self.peek().kind != "EOF":
            res.append(self.parse_qarg())
            if not self.match("COMMA"):
                break
        return res

    def parse_qarg(self) -> QArg:
        reg_tok = self.consume("IDENT")
        idx_expr: str | None = None
        end_expr: str | None = None
        end_tok = reg_tok
        if self.match("LBRACK"):
            idx_expr = self.read_expr_until({"RBRACK", "DOTDOT"})
            if self.match("DOTDOT"):
                end_expr = self.read_expr_until({"RBRACK"})
            end_tok = self.consume("RBRACK")
        return QArg(
            reg=reg_tok.value,
            index_expr=idx_expr,
            end_expr=end_expr,
            span=self._span_from(reg_tok, end_tok),
        )

    def parse_carg_list(self) -> list[CArg]:
        res: list[CArg] = []
        while self.peek().kind != "SEMI" and self.peek().kind != "EOF":
            reg_tok = self.consume("IDENT")
            idx_expr: str | None = None
            end_expr: str | None = None
            end_tok = reg_tok
            if self.match("LBRACK"):
                idx_expr = self.read_expr_until({"RBRACK", "DOTDOT"})
                if self.match("DOTDOT"):
                    end_expr = self.read_expr_until({"RBRACK"})
                end_tok = self.consume("RBRACK")
            res.append(
                CArg(
                    reg=reg_tok.value,
                    index_expr=idx_expr,
                    end_expr=end_expr,
                    span=self._span_from(reg_tok, end_tok),
                )
            )
            if not self.match("COMMA"):
                break
        return res

    def read_expr_until(self, stop_kinds: set[str]) -> str:
        parts: list[str] = []
        depth_paren = 0
        depth_brack = 0
        while self.peek().kind != "EOF":
            tok = self.peek()
            if depth_paren == 0 and depth_brack == 0 and tok.kind in stop_kinds:
                break
            self.pos += 1
            if tok.kind == "LPAREN":
                depth_paren += 1
            elif tok.kind == "RPAREN":
                depth_paren -= 1
            elif tok.kind == "LBRACK":
                depth_brack += 1
            elif tok.kind == "RBRACK":
                depth_brack -= 1
            parts.append(tok.value)
        return "".join(parts).strip()

    def read_expr_list(self, end_kind: str) -> list[str]:
        items: list[str] = []
        while self.peek().kind != end_kind and self.peek().kind != "EOF":
            expr_str = self.read_expr_until({"COMMA", end_kind})
            if expr_str:
                items.append(expr_str)
            self.match("COMMA")
        return items


def parse_feynman(source: str, filename: str = "<input>") -> FeynmanProgram:
    """Parse a `.fyn` source string into a `FeynmanProgram` AST with source spans."""
    _ = filename
    tokens = _tokenize(source)
    parser = _Parser(tokens)
    return parser.parse_program()
