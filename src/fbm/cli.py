"""Master `fbm` CLI driver with subcommands: compile, verify, chips, benchmark, submit, serve."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

from bohr import load_bhr, load_bhr_json, parse_qasm_to_bohr
from fbm import compile_source_to_maxwell, list_chip_ids, load_chip, run_benchmark_suite
from fbm.server import run_server
from feynman import FeynmanError, check_feynman, parse_feynman
from maxwell import MaxwellVerificationError, verify_maxwell_program
from maxwell.ir import dump_mxw, load_mxw, load_mxw_json
from maxwell_submit import GateVerificationError, check_gate, submit_artifact


def _cmd_compile(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    if not in_path.exists():
        print(f"fbm compile: file not found: {in_path}", file=sys.stderr)
        return 1

    try:
        res = compile_source_to_maxwell(
            source=in_path,
            target_chip=args.target,
            opt_level=args.opt_level,
            dialect=args.dialect,
            seed=args.seed,
            shots=args.shots,
            check_equivalence=not args.no_verify,
        )
    except (FeynmanError, MaxwellVerificationError, ValueError, KeyError) as exc:
        if isinstance(exc, FeynmanError):
            src = in_path.read_text(encoding="utf-8")
            print(exc.format_diagnostic(src, str(in_path)), file=sys.stderr)
        else:
            print(f"fbm compile error: {exc}", file=sys.stderr)
        return 1

    if args.emit_bhr:
        Path(args.emit_bhr).write_text(res.bhr_text, encoding="utf-8", newline="\n")
    if args.emit_mxw:
        Path(args.emit_mxw).write_text(dump_mxw(res.maxwell_result.program), encoding="utf-8", newline="\n")

    artifact = res.maxwell_result.artifact_text
    if args.output:
        out_p = Path(args.output)
        out_p.write_text(artifact, encoding="utf-8", newline="\n")
        man_p = (
            Path(args.manifest)
            if args.manifest
            else out_p.with_name(f"{out_p.stem}.manifest.json")
        )
        man_p.write_text(
            json.dumps(res.maxwell_result.manifest, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        mxw_p = out_p.with_name(f"{out_p.stem}.mxw")
        mxw_p.write_text(dump_mxw(res.maxwell_result.program), encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(artifact)
        if not artifact.endswith("\n"):
            sys.stdout.write("\n")
        if args.manifest:
            Path(args.manifest).write_text(
                json.dumps(res.maxwell_result.manifest, indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    if not in_path.exists():
        print(f"fbm verify: file not found: {in_path}", file=sys.stderr)
        return 1

    text = in_path.read_text(encoding="utf-8")
    try:
        if in_path.name.endswith(".manifest.json"):
            art_arg = getattr(args, "artifact_opt", None) or args.artifact
            if not art_arg:
                print(
                    "fbm verify: --artifact is required when verifying a .manifest.json",
                    file=sys.stderr,
                )
                return 1
            gate_res = check_gate(
                manifest_path=in_path,
                artifact_path=Path(art_arg),
                shots=args.shots,
                max_cost_usd=args.max_cost_usd,
            )
            print(
                f"OK: 7-point pre-flight gate verified for '{gate_res.target_chip}' "
                f"(SHA-256: {gate_res.computed_sha256[:16]}..., est. cost: ${gate_res.estimated_cost_usd:.4f})"
            )
            return 0

        if in_path.suffix == ".fyn":
            prog = parse_feynman(text)
            check_feynman(prog)
            print(f"OK: Feynman program '{prog.module_name}' passed F1-F6 verification.")
            return 0

        if in_path.name.endswith(".bhr.json"):
            bprog = load_bhr_json(text)
            bprog.verify_linearity()
            print(f"OK: Bohr JSON IR '{bprog.module_name}' passed linear SSA verification.")
            return 0

        if in_path.suffix == ".bhr":
            bprog = load_bhr(text)
            bprog.verify_linearity()
            print(f"OK: Bohr IR '{bprog.module_name}' passed linear SSA verification.")
            return 0

        if in_path.suffix == ".qasm":
            bprog = parse_qasm_to_bohr(text)
            bprog.verify_linearity()
            print(
                f"OK: OpenQASM program passed Bohr SSA verification ({bprog.num_qubits} qubits)."
            )
            return 0

        if in_path.suffix == ".mxw" or in_path.name.endswith(".mxw.json"):
            mprog = load_mxw_json(text) if in_path.name.endswith(".json") else load_mxw(text)
            chip = load_chip(args.target or mprog.target_chip)
            verify_maxwell_program(mprog, chip, raise_on_error=True)
            print(f"OK: Maxwell program passed W1-W9 hardware verification on '{chip.name}'.")
            return 0

        print(f"fbm verify: unsupported file extension for '{in_path}'", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"fbm verify failed: {exc}", file=sys.stderr)
        return 1


def _cmd_chips(args: argparse.Namespace) -> int:
    if args.chip:
        try:
            c = load_chip(args.chip)
        except KeyError as exc:
            print(f"fbm chips: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(c.raw_data, indent=2))
        return 0

    chip_ids = list_chip_ids()
    rows = []
    for cid in chip_ids:
        c = load_chip(cid)
        if args.modality and c.modality != args.modality:
            continue
        if args.vendor and c.vendor != args.vendor:
            continue
        rows.append(
            {
                "chip_id": cid,
                "name": c.name,
                "vendor": c.vendor,
                "modality": c.modality,
                "qubits": c.num_qubits,
                "topology": c.topology,
                "entangler": c.entangler,
                "default_dialect": c.default_dialect,
            }
        )
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0

    print(
        f"{'CHIP ID':<28} {'VENDOR':<14} {'MODALITY':<24} "
        f"{'QUBITS':>6} {'ENTANGLER':<11} {'DIALECT':<16}"
    )
    print("-" * 104)
    for r in rows:
        print(
            f"{r['chip_id']:<28} {r['vendor']:<14} {r['modality']:<24} "
            f"{r['qubits']:>6} {r['entangler']:<11} {r['default_dialect']:<16}"
        )
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    chips = args.chip if args.chip else None
    try:
        entries = run_benchmark_suite(
            chips=chips,
            opt_level=args.opt_level,
            shots=args.shots,
            circuits=args.circuit,
        )
    except Exception as exc:
        print(f"fbm benchmark error: {exc}", file=sys.stderr)
        return 1

    payload = [e.to_dict() for e in entries]
    if args.output:
        Path(args.output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    header = (
        f"{'CIRCUIT':<28} {'CHIP':<18} {'MODALITY':<24} {'Q':>2} "
        f"{'BOHR':>7} {'1Q':>4} {'2Q':>4} {'SWAPS':>5} {'DEPTH':>5} {'FIDELITY':>9}"
    )
    print(header)
    print("-" * len(header))
    for e in entries:
        bohr_str = f"{e.bohr_ops_pre_opt}->{e.bohr_ops_post_opt}"
        print(
            f"{e.circuit:<28} {e.chip:<18} {e.modality:<24} {e.logical_qubits:>2} "
            f"{bohr_str:>7} {e.maxwell_1q_gates:>4} {e.maxwell_2q_gates:>4} "
            f"{e.routing_swaps:>5} {e.circuit_depth:>5} {e.estimated_fidelity:>9.4f}"
        )
    return 0


def _cmd_submit(args: argparse.Namespace) -> int:
    from maxwell_submit.cli import _discover_mxw_program

    manifest_p = Path(args.manifest)
    artifact_p = Path(args.artifact)
    try:
        prog = _discover_mxw_program(manifest_p, artifact_p, args.mxw)
        receipt = submit_artifact(
            manifest_path=manifest_p,
            artifact_path=artifact_p,
            provider=args.provider,
            shots=args.shots,
            max_cost_usd=args.max_cost_usd,
            noisy=args.noisy,
            seed=args.seed,
            program=prog,
            live=args.live,
            braket_device=args.braket_device,
            wait_timeout_seconds=args.wait_timeout,
        )
    except (GateVerificationError, ValueError, FileNotFoundError, PermissionError) as exc:
        print(f"fbm submit error: {exc}", file=sys.stderr)
        return 1

    out_text = json.dumps(receipt.to_dict(), indent=2)
    if args.output:
        Path(args.output).write_text(out_text + "\n", encoding="utf-8")
    else:
        print(out_text)
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    return run_server(mode=args.mode, host=args.host, port=args.port)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fbm",
        description="Feynman-Bohr-Maxwell (fbm): End-to-End Quantum Compiler Toolchain",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_comp = sub.add_parser("compile", help="Compile .fyn, .qasm, or .bhr to target QPU artifacts")
    p_comp.add_argument("input", help="Input source file (.fyn, .qasm, .bhr, .bhr.json)")
    p_comp.add_argument("-t", "--target", default="ibm_fez", help="Target QPU chip ID")
    p_comp.add_argument("-O", "--opt-level", type=int, default=3, choices=[0, 1, 2, 3])
    p_comp.add_argument("-d", "--dialect", default=None, help="Override output dialect")
    p_comp.add_argument("-o", "--output", default=None, help="Output artifact path")
    p_comp.add_argument("--manifest", default=None, help="Output .manifest.json path")
    p_comp.add_argument("--emit-bhr", default=None, help="Dump intermediate optimized .bhr file")
    p_comp.add_argument("--emit-mxw", default=None, help="Dump physical .mxw assembly file")
    p_comp.add_argument("--shots", type=int, default=1024, help="Default shot count in manifest")
    p_comp.add_argument("--seed", type=int, default=42, help="Deterministic routing seed")
    p_comp.add_argument("--no-verify", action="store_true", help="Skip unitary equivalence check")
    p_comp.set_defaults(func=_cmd_compile)

    p_ver = sub.add_parser("verify", help="Verify .fyn, .bhr, .mxw, or .manifest.json + artifact")
    p_ver.add_argument("input", help="Path to file to verify")
    p_ver.add_argument(
        "artifact", nargs="?", default=None, help="Artifact path if verifying manifest"
    )
    p_ver.add_argument(
        "-a", "--artifact", dest="artifact_opt", default=None, help="Artifact path if verifying manifest"
    )
    p_ver.add_argument("-t", "--target", default=None, help="Target chip override for .mxw")
    p_ver.add_argument("--shots", type=int, default=1024)
    p_ver.add_argument("--max-cost-usd", type=float, default=None)
    p_ver.set_defaults(func=_cmd_verify)

    p_chips = sub.add_parser("chips", help="List or inspect the 60 QPU hardware profiles")
    p_chips.add_argument("--chip", default=None, help="Inspect a single chip profile as JSON")
    p_chips.add_argument("--modality", default=None, help="Filter by modality")
    p_chips.add_argument("--vendor", default=None, help="Filter by vendor")
    p_chips.add_argument("--json", action="store_true", help="Emit JSON array")
    p_chips.set_defaults(func=_cmd_chips)

    p_bench = sub.add_parser(
        "benchmark",
        help="Run the 7-circuit cross-modality benchmark suite across target QPU chips",
    )
    p_bench.add_argument(
        "--chip",
        action="append",
        default=None,
        help="Target chip ID to include in benchmark (repeatable; defaults to 11 chips across all 8 modalities)",
    )
    p_bench.add_argument(
        "--circuit",
        action="append",
        default=None,
        help="Benchmark circuit filename filter (repeatable; defaults to all 7 benchmark circuits)",
    )
    p_bench.add_argument("-O", "--opt-level", type=int, default=3, choices=[0, 1, 2, 3])
    p_bench.add_argument("--shots", type=int, default=1024, help="Simulation shots per benchmark")
    p_bench.add_argument("--json", action="store_true", help="Emit benchmark results as JSON")
    p_bench.add_argument("-o", "--output", default=None, help="Write JSON benchmark report to path")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_sub = sub.add_parser("submit", help="Verify 7-point gate and submit/simulate artifact")
    p_sub.add_argument("manifest", help="Path to .manifest.json")
    p_sub.add_argument("artifact", help="Path to compiled target artifact")
    p_sub.add_argument("--provider", default="local")
    p_sub.add_argument("--shots", type=int, default=1024)
    p_sub.add_argument("--max-cost-usd", type=float, default=None)
    p_sub.add_argument("--mxw", default=None)
    p_sub.add_argument("--noisy", action="store_true")
    p_sub.add_argument("--seed", type=int, default=42)
    p_sub.add_argument("--live", action="store_true")
    p_sub.add_argument("--braket-device", default=None)
    p_sub.add_argument("--wait-timeout", type=float, default=60.0)
    p_sub.add_argument("-o", "--output", default=None)
    p_sub.set_defaults(func=_cmd_submit)

    p_srv = sub.add_parser("serve", help="Run JSON-RPC 2.0 / HTTP language-agnostic server")
    p_srv.add_argument("--mode", choices=["stdio", "http"], default="stdio")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)
    p_srv.set_defaults(func=_cmd_serve)

    args = parser.parse_args(argv)
    func: Callable[[argparse.Namespace], int] = args.func
    return func(args)


if __name__ == "__main__":
    raise SystemExit(main())
