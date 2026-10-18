"""Feynman (.fyn) high-level quantum language frontend."""

from bohr.ir import BohrProgram
from feynman.ast import (
    FeynmanDiagnostic,
    FeynmanError,
    FeynmanProgram,
    SourceSpan,
)
from feynman.checker import CheckedContext, check_feynman
from feynman.lower import invert_bohr_ops, lower_feynman
from feynman.parser import (
    eval_complex_expr,
    eval_int_expr,
    eval_real_expr,
    load_grammar_text,
    parse_feynman,
)


def compile_feynman_to_bohr(source: str, filename: str = "<input>") -> BohrProgram:
    """Compile Feynman source text into a verified BohrProgram."""
    return lower_feynman(source)


verify_feynman_program = check_feynman

__all__ = [
    "CheckedContext",
    "FeynmanDiagnostic",
    "FeynmanError",
    "FeynmanProgram",
    "SourceSpan",
    "check_feynman",
    "compile_feynman_to_bohr",
    "eval_complex_expr",
    "eval_int_expr",
    "eval_real_expr",
    "invert_bohr_ops",
    "load_grammar_text",
    "lower_feynman",
    "parse_feynman",
    "verify_feynman_program",
]

