"""Command-line interface for the Maxwell hardware compiler (`maxwellc`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bohr.codec import parse_bhr_text
from bohr.ir import BohrProgram
from maxwell import (
    SUPPORTED_DIALECTS,
    MaxwellProgram,
    build_manifest,
    compile_bohr_to_maxwell,
    emit_artifact,
    list_chips,
    load_chip,
    verify_maxwell_program,
)


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for `maxwellc`."""
    parser = argparse.ArgumentParser(
        prog="maxwellc",
        description="Maxwell Physical Quantum Hardware Compiler & Verifier",
    )
    parser.add_argument("input", nargs="?", help="Input .bhr, .bhr.json, .mxw, or .mxw.json file")
    parser.add_argument("--chip", "-c", default="ibm_fez", help="Target QPU chip name")
    parser.add_argument(
        "--emit",
        "-e",
        choices=list(SUPPORTED_DIALECTS),
        default=None,
        help="Target emission dialect (defaults to chip's native dialect or mxw)",
    )
    parser.add_argument("-O", "--opt-level", type=int, choices=[0, 1, 2, 3], default=3)
    parser.add_argument("-o", "--output", help="Output file path")
    parser.add_argument("--manifest", help="Output .manifest.json file path")
    parser.add_argument("--list-chips", action="store_true", help="List all registered QPU chips")
    parser.add_argument("--verify-only", action="store_true", help="Verify an existing .mxw file")

    args = parser.parse_args(argv)

    if args.list_chips:
        chips = list_chips()
        for c in chips:
            print(
                f"{c.name:28s} | {c.vendor:18s} | {c.modality:24s} | "
                f"{c.qubits:4d}Q | {c.entangler or 'ising':10s} | {c.status}"
            )
        return 0

    if not args.input:
        parser.error("Input file is required unless --list-chips is specified.")

    in_path = Path(args.input)
    text = in_path.read_text(encoding="utf-8")

    if args.verify_only or in_path.suffix == ".mxw" or in_path.name.endswith(".mxw.json"):
        if in_path.name.endswith(".mxw.json"):
            mxw_prog = MaxwellProgram.from_json(text)
        else:
            mxw_prog = MaxwellProgram.from_mxw_text(text)
        chip = load_chip(mxw_prog.chip or args.chip)
        verify_maxwell_program(mxw_prog, chip=chip, raise_on_error=True)
        if args.verify_only:
            print(f"Verified {in_path.name} against '{chip.name}' (W1-W9 passed).")
            return 0
    else:
        if in_path.name.endswith(".bhr.json") or in_path.suffix == ".json":
            bhr_prog = BohrProgram.from_json(text)
        else:
            bhr_prog = parse_bhr_text(text, name=in_path.stem)
        mxw_prog = compile_bohr_to_maxwell(
            bhr_prog,
            chip_name=args.chip,
            opt_level=args.opt_level,
            verify=True,
            check_equivalence=True,
        )
        chip = load_chip(mxw_prog.chip)

    dialect = args.emit or "mxw"
    artifact_text = emit_artifact(mxw_prog, dialect=dialect, chip=chip)

    if args.output:
        out_path = Path(args.output)
        out_path.write_text(artifact_text, encoding="utf-8", newline="\n")
        manifest_path = (
            Path(args.manifest)
            if args.manifest
            else out_path.with_suffix(out_path.suffix + ".manifest.json")
        )
        manifest = build_manifest(
            mxw_prog,
            artifact_text=artifact_text,
            dialect=dialect,
            chip=chip,
            routed_swaps=int(mxw_prog.metadata.get("routed_swaps", 0)),
            fused_swaps=int(mxw_prog.metadata.get("fused_swaps", 0)),
            virtual_z_count=int(mxw_prog.metadata.get("virtual_z_count", 0)),
        )
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(artifact_text)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
