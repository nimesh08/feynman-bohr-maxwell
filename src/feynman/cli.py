"""Standalone CLI for the Feynman (.fyn) Language Frontend (`feynmanc`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bohr.codec import dump_bhr, dump_bhr_json
from feynman.ast import FeynmanError
from feynman.checker import check_feynman
from feynman.lower import lower_feynman
from feynman.parser import parse_feynman


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="feynmanc",
        description="Feynman (.fyn) Quantum Language Static Verifier and Bohr Lowering Compiler",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Run F1-F6 static semantic & unitarity checks on a .fyn file")
    p_check.add_argument("input", help="Input .fyn source file")

    p_lower = sub.add_parser("lower", help="Lower a .fyn source file into Bohr (.bhr or .bhr.json)")
    p_lower.add_argument("input", help="Input .fyn source file")
    p_lower.add_argument("-o", "--output", default=None, help="Output .bhr or .bhr.json path")
    p_lower.add_argument("--json", action="store_true", help="Emit .bhr.json format to stdout if -o is not set")

    p_ast = sub.add_parser("ast", help="Parse a .fyn file and dump its AST as JSON")
    p_ast.add_argument("input", help="Input .fyn source file")

    if argv is None:
        argv = sys.argv[1:]
    else:
        argv = list(argv)
    if argv and argv[0] not in ("check", "lower", "ast", "-h", "--help"):
        argv = ["lower"] + argv

    args = parser.parse_args(argv)
    src = Path(args.input).read_text(encoding="utf-8")

    try:
        if args.command == "check":
            prog = parse_feynman(src)
            ctx = check_feynman(prog)
            sys.stdout.write(
                f"OK: module '{prog.module_name}' passed F1-F6 static verification "
                f"(qubits={ctx.num_qubits}, clbits={ctx.num_clbits})\n"
            )
            return 0

        if args.command == "lower":
            bohr_prog = lower_feynman(src)
            if args.output:
                out_p = Path(args.output)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                if out_p.name.endswith(".json") or args.json:
                    out_p.write_text(dump_bhr_json(bohr_prog), encoding="utf-8")
                else:
                    out_p.write_text(dump_bhr(bohr_prog), encoding="utf-8")
            else:
                if args.json:
                    sys.stdout.write(dump_bhr_json(bohr_prog) + "\n")
                else:
                    sys.stdout.write(dump_bhr(bohr_prog))
            return 0

        if args.command == "ast":
            prog = parse_feynman(src)
            sys.stdout.write(json.dumps(prog.to_dict(), indent=2) + "\n")
            return 0

    except FeynmanError as err:
        sys.stderr.write(f"{err}\n")
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
