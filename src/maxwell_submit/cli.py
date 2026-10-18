"""CLI entrypoint for `maxwell-submit`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from maxwell.ir import MaxwellProgram, load_mxw, load_mxw_json
from maxwell_submit import GateVerificationError, submit_artifact


def _discover_mxw_program(
    manifest_path: Path, artifact_path: Path, mxw_arg: str | None
) -> MaxwellProgram | None:
    if mxw_arg:
        p = Path(mxw_arg)
        if p.exists():
            text = p.read_text(encoding="utf-8")
            return load_mxw_json(text) if p.name.endswith(".json") else load_mxw(text)
    if artifact_path.suffix == ".mxw" and artifact_path.exists():
        return load_mxw(artifact_path.read_text(encoding="utf-8"))
    if artifact_path.name.endswith(".mxw.json") and artifact_path.exists():
        return load_mxw_json(artifact_path.read_text(encoding="utf-8"))

    # Check sibling .mxw or .mxw.json files matching stem
    stem = manifest_path.name
    if stem.endswith(".manifest.json"):
        base = stem[: -len(".manifest.json")]
        cand_mxw = manifest_path.with_name(f"{base}.mxw")
        if cand_mxw.exists():
            return load_mxw(cand_mxw.read_text(encoding="utf-8"))
        cand_json = manifest_path.with_name(f"{base}.mxw.json")
        if cand_json.exists():
            return load_mxw_json(cand_json.read_text(encoding="utf-8"))
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="maxwell-submit",
        description="Verify 7-point gate and submit Maxwell artifacts to local simulator or cloud QPUs.",
    )
    parser.add_argument("manifest", help="Path to .manifest.json file")
    parser.add_argument("artifact", help="Path to compiled target artifact (.qasm, .ll, .json, .mxw)")
    parser.add_argument(
        "--provider",
        default="local",
        choices=["local", "cassette", "braket", "azure", "google", "ibm", "ibm_rest", "aqt", "alicebob"],
        help="Execution provider adapter (default: local)",
    )
    parser.add_argument("--shots", type=int, default=1024, help="Number of execution shots (default: 1024)")
    parser.add_argument(
        "--max-cost-usd",
        type=float,
        default=None,
        help="Maximum allowed estimated cost in USD before aborting submission",
    )
    parser.add_argument("--mxw", default=None, help="Optional path to .mxw physical assembly for simulation")
    parser.add_argument("--noisy", action="store_true", help="Enable hardware-calibrated noise simulation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shot sampling")
    parser.add_argument("--live", action="store_true", help="Perform live network submission to cloud QPU")
    parser.add_argument(
        "--braket-device",
        default=None,
        help="Optional AWS Braket device alias (e.g. sv1, dm1, iqm_garnet, aqt_ibex_q1, quera_aquila) or ARN",
    )
    parser.add_argument(
        "--wait-timeout",
        type=float,
        default=60.0,
        help="Maximum seconds to poll a live cloud quantum task before returning queued receipt (default: 60)",
    )
    parser.add_argument("-o", "--output", default=None, help="Write JSON submission receipt to path")

    args = parser.parse_args(argv)
    manifest_path = Path(args.manifest)
    artifact_path = Path(args.artifact)

    try:
        prog = _discover_mxw_program(manifest_path, artifact_path, args.mxw)
        receipt = submit_artifact(
            manifest_path=manifest_path,
            artifact_path=artifact_path,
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
        print(f"maxwell-submit error: {exc}", file=sys.stderr)
        return 1

    out_text = json.dumps(receipt.to_dict(), indent=2)
    if args.output:
        Path(args.output).write_text(out_text + "\n", encoding="utf-8")
    else:
        print(out_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
