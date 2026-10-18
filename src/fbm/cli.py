"""Unified CLI entrypoint for `fbm` (`compile|opt|target|verify|run|chips|serve`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bohr import dump_bhr, dump_bhr_json, load_bhr, load_bhr_json, optimize_bohr
from bohr.qasm_frontend import parse_qasm_to_bohr
from fbm.server import create_server
from feynman import compile_feynman_to_bohr, parse_feynman, verify_feynman_program
from maxwell import compile_bohr_to_maxwell
from maxwell.ir import dump_mxw, load_mxw, load_mxw_json
from maxwell.registry.loader import list_chip_ids, load_chip_profile
from maxwell.verify.verifier import verify_maxwell
from maxwell_submit import check_gate, simulate_maxwell_program, submit_artifact


def _load_bohr_input(path: Path):
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".fyn":
        return compile_feynman_to_bohr(text, filename=str(path))
    if path.suffix == ".qasm":
        return parse_qasm_to_bohr(text)
    if path.name.endswith(".bhr.json") or path.suffix == ".json":
        return load_bhr_json(text)
    return load_bhr(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fbm",
        description="Feynman-Bohr-Maxwell (fbm) unified quantum compiler and execution CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # fbm compile
    p_comp = sub.add_parser("compile", help="Compile .fyn/.qasm/.bhr end-to-end to target QPU")
    p_comp.add_argument("input", help="Input source file (.fyn, .qasm, .bhr, .bhr.json)")
    p_comp.add_argument("-t", "--target", default="ibm_heron_r2", help="Target QPU chip ID")
    p_comp.add_argument("-O", "--opt-level", type=int, default=3, choices=[0, 1, 2, 3], help="Optimization level")
    p_comp.add_argument("-d", "--dialect", default=None, help="Target output dialect override")
    p_comp.add_argument("-o", "--output", default=None, help="Output artifact path")
    p_comp.add_argument("--manifest", default=None, help="Output .manifest.json path")
    p_comp.add_argument("--mxw", default=None, help="Output .mxw assembly path")
    p_comp.add_argument("--shots", type=int, default=1024, help="Shot count for manifest cost estimation")

    # fbm opt
    p_opt = sub.add_parser("opt", help="Optimize a Bohr SSA IR (.bhr or .bhr.json) program")
    p_opt.add_argument("input", help="Input .fyn, .qasm, .bhr, or .bhr.json file")
    p_opt.add_argument("-O", "--opt-level", type=int, default=3, choices=[0, 1, 2, 3])
    p_opt.add_argument("-o", "--output", default=None, help="Output .bhr or .bhr.json path")
    p_opt.add_argument("--json", action="store_true", help="Emit .bhr.json format")

    # fbm target
    p_tgt = sub.add_parser("target", help="Target a Bohr IR program to a physical QPU chip")
    p_tgt.add_argument("input", help="Input .bhr or .bhr.json file")
    p_tgt.add_argument("-t", "--target", required=True, help="Target QPU chip ID")
    p_tgt.add_argument("-O", "--opt-level", type=int, default=3, choices=[0, 1, 2, 3])
    p_tgt.add_argument("-d", "--dialect", default=None)
    p_tgt.add_argument("-o", "--output", default=None)
    p_tgt.add_argument("--manifest", default=None)

    # fbm verify
    p_ver = sub.add_parser("verify", help="Verify Feynman (.fyn), Maxwell (.mxw), or Manifest+Artifact")
    p_ver.add_argument("input", help="Path to .fyn, .mxw, or .manifest.json")
    p_ver.add_argument("artifact", nargs="?", default=None, help="Artifact path when verifying .manifest.json")

    # fbm run
    p_run = sub.add_parser("run", help="Compile and execute a quantum program on simulator or cloud adapter")
    p_run.add_argument("input", help="Path to .fyn, .qasm, .bhr, .mxw, or .manifest.json")
    p_run.add_argument("artifact", nargs="?", default=None, help="Artifact path if input is .manifest.json")
    p_run.add_argument("-t", "--target", default="ibm_heron_r2", help="Target QPU chip ID")
    p_run.add_argument("-O", "--opt-level", type=int, default=3, choices=[0, 1, 2, 3])
    p_run.add_argument("--provider", default="local", help="Provider adapter (local, cassette, braket, ibm_rest, ...)")
    p_run.add_argument("--shots", type=int, default=1024)
    p_run.add_argument("--max-cost-usd", type=float, default=None)
    p_run.add_argument("--noisy", action="store_true")
    p_run.add_argument("--seed", type=int, default=42)

    # fbm chips
    p_chips = sub.add_parser("chips", help="List or inspect supported hardware QPU profiles")
    p_chips.add_argument("--chip", default=None, help="Inspect a specific chip ID")
    p_chips.add_argument("--modality", default=None, help="Filter chips by modality")
    p_chips.add_argument("--vendor", default=None, help="Filter chips by vendor")
    p_chips.add_argument("--json", action="store_true", help="Output JSON")

    # fbm serve
    p_srv = sub.add_parser("serve", help="Start HTTP/JSON-RPC 2.0 server for multi-language SDKs")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)

    args = parser.parse_args(argv)

    try:
        if args.command in ("compile", "target"):
            in_path = Path(args.input)
            dag = _load_bohr_input(in_path)
            dag_opt = optimize_bohr(dag, opt_level=args.opt_level)
            shots = getattr(args, "shots", 1024)
            res = compile_bohr_to_maxwell(
                dag_opt,
                target_chip=args.target,
                opt_level=args.opt_level,
                dialect=args.dialect,
                shots=shots,
            )
            if args.output:
                out_p = Path(args.output)
                out_p.write_text(res.artifact_text, encoding="utf-8", newline="\n")
                mxw_p = Path(args.mxw) if getattr(args, "mxw", None) else out_p.with_suffix(".mxw")
                mxw_p.write_text(dump_mxw(res.program), encoding="utf-8", newline="\n")
                man_p = (
                    Path(args.manifest)
                    if args.manifest
                    else out_p.with_name(f"{out_p.stem}.manifest.json")
                )
                man_p.write_text(json.dumps(res.manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
            else:
                if getattr(args, "mxw", None):
                    Path(args.mxw).write_text(dump_mxw(res.program), encoding="utf-8", newline="\n")
                if args.manifest:
                    Path(args.manifest).write_text(json.dumps(res.manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
                print(res.artifact_text, end="" if res.artifact_text.endswith("\n") else "\n")
            return 0

        if args.command == "opt":
            in_path = Path(args.input)
            dag = _load_bohr_input(in_path)
            opt_dag = optimize_bohr(dag, opt_level=args.opt_level)
            use_json = args.json or (args.output and args.output.endswith(".json"))
            text = dump_bhr_json(opt_dag) if use_json else dump_bhr(opt_dag)
            if args.output:
                Path(args.output).write_text(text + ("\n" if not text.endswith("\n") else ""), encoding="utf-8")
            else:
                print(text, end="" if text.endswith("\n") else "\n")
            return 0

        if args.command == "verify":
            in_path = Path(args.input)
            if in_path.suffix == ".fyn":
                prog = parse_feynman(in_path.read_text(encoding="utf-8"), filename=str(in_path))
                verify_feynman_program(prog)
                print(f"Verified Feynman program '{in_path.name}' (F1-F6 passed).")
                return 0
            if in_path.name.endswith(".manifest.json") or args.artifact:
                if not args.artifact:
                    raise ValueError("Artifact path is required when verifying a .manifest.json file.")
                gate_res = check_gate(in_path, Path(args.artifact))
                print(
                    f"Verified 7-point submission gate for '{in_path.name}' "
                    f"(SHA-256: {gate_res.computed_sha256[:16]}...)."
                )
                return 0
            text = in_path.read_text(encoding="utf-8")
            mxw_prog = load_mxw_json(text) if in_path.name.endswith(".json") else load_mxw(text)
            prof = load_chip_profile(mxw_prog.target_chip)
            verify_maxwell(mxw_prog, prof)
            print(f"Verified Maxwell program '{in_path.name}' on '{prof.id}' (W1-W9 passed).")
            return 0

        if args.command == "run":
            in_path = Path(args.input)
            if in_path.name.endswith(".manifest.json") and args.artifact:
                receipt = submit_artifact(
                    manifest_path=in_path,
                    artifact_path=Path(args.artifact),
                    provider=args.provider,
                    shots=args.shots,
                    max_cost_usd=args.max_cost_usd,
                    noisy=args.noisy,
                    seed=args.seed,
                )
                print(json.dumps(receipt.to_dict(), indent=2))
                return 0
            if in_path.suffix == ".mxw":
                mxw_prog = load_mxw(in_path.read_text(encoding="utf-8"))
                sim = simulate_maxwell_program(mxw_prog, shots=args.shots, noisy=args.noisy, seed=args.seed)
                print(json.dumps(sim.histogram.to_dict(), indent=2))
                return 0

            dag = _load_bohr_input(in_path)
            dag_opt = optimize_bohr(dag, opt_level=args.opt_level)
            res = compile_bohr_to_maxwell(
                dag_opt,
                target_chip=args.target,
                opt_level=args.opt_level,
                shots=args.shots,
            )
            if args.max_cost_usd is not None:
                est = float(res.manifest["estimated_cost_usd"])
                if est > args.max_cost_usd:
                    raise ValueError(
                        f"Estimated cost ${est:.4f} USD exceeds --max-cost-usd ${args.max_cost_usd:.4f} USD"
                    )
            sim = simulate_maxwell_program(res.program, shots=args.shots, noisy=args.noisy, seed=args.seed)
            out_doc = {
                "target_chip": args.target,
                "provider": args.provider,
                "shots": args.shots,
                "routed_swaps": res.program.routed_swaps,
                "estimated_fidelity": res.manifest["estimated_fidelity"],
                "estimated_cost_usd": res.manifest["estimated_cost_usd"],
                "histogram": sim.histogram.to_dict(),
                "exact_probabilities": sim.exact_probabilities,
            }
            print(json.dumps(out_doc, indent=2))
            return 0

        if args.command == "chips":
            if args.chip:
                prof = load_chip_profile(args.chip)
                info = {
                    "id": prof.id,
                    "vendor": prof.vendor,
                    "modality": prof.modality,
                    "num_qubits": prof.num_qubits,
                    "topology": prof.topology_type,
                    "native_1q_gates": list(prof.native_1q_gates),
                    "native_2q_gates": list(prof.native_2q_gates),
                    "default_dialect": prof.default_dialect,
                }
                print(json.dumps(info, indent=2))
                return 0
            chip_ids = list_chip_ids()
            rows = []
            for cid in chip_ids:
                p = load_chip_profile(cid)
                if args.modality and p.modality != args.modality:
                    continue
                if args.vendor and p.vendor != args.vendor:
                    continue
                rows.append(
                    {
                        "id": p.id,
                        "vendor": p.vendor,
                        "modality": p.modality,
                        "qubits": p.num_qubits,
                        "topology": p.topology_type,
                        "dialect": p.default_dialect,
                    }
                )
            if args.json:
                print(json.dumps(rows, indent=2))
            else:
                for r in rows:
                    print(
                        f"{r['id']:28s} | {r['vendor']:14s} | {r['modality']:22s} | "
                        f"{r['qubits']:5d}Q | {r['topology']:16s} | {r['dialect']}"
                    )
            return 0

        if args.command == "serve":
            srv = create_server(host=args.host, port=args.port)
            print(f"FBM JSON-RPC server listening on http://{args.host}:{args.port}")
            srv.serve_forever()
            return 0

    except Exception as exc:  # noqa: BLE001
        print(f"fbm error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
