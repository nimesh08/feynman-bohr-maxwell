"""Standalone CLI for the Bohr Linear Quantum SSA IR Optimizer (`bohrc`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bohr.codec import dump_bhr, dump_bhr_json, load_bhr, load_bhr_json
from bohr.ir import BohrProgram
from bohr.passes import optimize_bohr
from bohr.qasm_frontend import import_qasm


def load_bohr_file(path: str | Path) -> BohrProgram:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".qasm" or text.lstrip().startswith("OPENQASM"):
        return import_qasm(text, module_name=p.stem)
    if p.name.endswith(".json") or text.lstrip().startswith("{"):
        return load_bhr_json(text)
    return load_bhr(text)


def save_bohr_file(prog: BohrProgram, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.name.endswith(".json"):
        p.write_text(dump_bhr_json(prog), encoding="utf-8")
    else:
        p.write_text(dump_bhr(prog), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bohrc",
        description="Bohr Linear Quantum SSA IR Optimizer and OpenQASM Importer",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # bohrc opt
    p_opt = sub.add_parser("opt", help="Optimize a .bhr or .bhr.json module")
    p_opt.add_argument("input", help="Input .bhr or .bhr.json file")
    p_opt.add_argument("-O0", dest="opt_level", action="store_const", const=0, help="Optimization level 0")
    p_opt.add_argument("-O1", dest="opt_level", action="store_const", const=1, help="Optimization level 1")
    p_opt.add_argument("-O2", dest="opt_level", action="store_const", const=2, help="Optimization level 2 (default)")
    p_opt.add_argument("-O3", dest="opt_level", action="store_const", const=3, help="Optimization level 3")
    p_opt.add_argument("--opt-level", type=int, choices=[0, 1, 2, 3], default=None, help="Optimization level (0-3)")
    p_opt.add_argument("--passes", type=str, default=None, help="Comma-separated pass names")
    p_opt.add_argument("-o", "--output", default=None, help="Output .bhr or .bhr.json file")

    # bohrc import-qasm
    p_qasm = sub.add_parser("import-qasm", help="Import OpenQASM 2.0/3.0 into Bohr IR")
    p_qasm.add_argument("input", help="Input .qasm file")
    p_qasm.add_argument("-o", "--output", default=None, help="Output .bhr or .bhr.json file")

    # bohrc stats
    p_stats = sub.add_parser("stats", help="Print gate counts, depth, and SSA metrics for a Bohr module")
    p_stats.add_argument("input", help="Input .bhr or .bhr.json file")
    p_stats.add_argument("--json", action="store_true", help="Output statistics as JSON")

    if argv is None:
        argv = sys.argv[1:]
    else:
        argv = list(argv)
    if argv and argv[0] not in ("opt", "import-qasm", "stats", "-h", "--help"):
        argv = ["opt"] + argv

    args = parser.parse_args(argv)

    if args.command == "opt":
        prog = load_bohr_file(args.input)
        level = args.opt_level if args.opt_level is not None else 2
        pass_list = [p.strip() for p in args.passes.split(",") if p.strip()] if args.passes else None
        opt_prog = optimize_bohr(prog, opt_level=level, passes=pass_list)
        if args.output:
            save_bohr_file(opt_prog, args.output)
        else:
            sys.stdout.write(dump_bhr(opt_prog))
        return 0

    if args.command == "import-qasm":
        p = Path(args.input)
        prog = import_qasm(p.read_text(encoding="utf-8"), module_name=p.stem)
        if args.output:
            save_bohr_file(prog, args.output)
        else:
            sys.stdout.write(dump_bhr(prog))
        return 0

    if args.command == "stats":
        prog = load_bohr_file(args.input)
        stats = {
            "module": prog.module_name,
            "num_qubits": prog.num_qubits,
            "num_clbits": prog.num_clbits,
            "total_ops": len(prog.topological_ops(include_alloc=False)),
            "two_qubit_gates": prog.two_qubit_gate_count(),
            "depth": prog.depth(),
            "gate_counts": prog.gate_counts(),
        }
        if args.json:
            sys.stdout.write(json.dumps(stats, indent=2) + "\n")
        else:
            sys.stdout.write(
                f"Module: @{stats['module']} (qubits={stats['num_qubits']}, clbits={stats['num_clbits']})\n"
                f"  Total ops:       {stats['total_ops']}\n"
                f"  2Q entanglers:   {stats['two_qubit_gates']}\n"
                f"  Circuit depth:   {stats['depth']}\n"
                f"  Gate breakdown:  {stats['gate_counts']}\n"
            )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
